from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed

from src.datasets.labels import labels_for_series
from src.evaluation.events import pool_events
from src.experiments.tune import DEFAULT_PCT, DEFAULTS, GRID, PCTS
from src.pipeline import run_one

RUNS_BASE = Path("experiments/runs")
MODELS = ("zscore", "iforest", "lof", "ocsvm")
ALERTS = {"k": 3, "n": 5, "cooldown_minutes": 15}

LEGACY_ID = "nab10_v1"
LEGACY_DIR = Path("experiments")
LEGACY_ROOT = "data/raw/NAB"
LEGACY_SHA256 = "381b8adf650c4171b675171cf715a7a3c6e06c2ae7f7e0c064f5e9492d88d5f6"

STATES = ("created", "tuned", "frozen", "final_done")


# ---------- small helpers ----------

def series_set_hash(keys: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:8]


def make_exp_id(dataset_id: str, keys: list[str], now: datetime | None = None) -> str:
    now = now or datetime.now()
    return f"{dataset_id}_{series_set_hash(keys)}_{now:%Y%m%d_%H%M%S}"


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _flat(m: dict) -> dict:
    return {k: v for k, v in m.items() if isinstance(v, (int, float))}


def _par(n_jobs: int, fn, tasks: list[tuple]) -> list:
    if n_jobs == 1:
        return [fn(*t) for t in tasks]
    return Parallel(n_jobs=n_jobs)(delayed(fn)(*t) for t in tasks)


def _run(root: str, key: str, model: str, params: dict, pct: float, eval_on: str,
         final: bool, alerts: dict) -> tuple:
    r = run_one(key, model, params=params, root=root, eval_on=eval_on, final=final, pct=pct,
                k=alerts["k"], n=alerts["n"], cool=pd.Timedelta(minutes=alerts["cooldown_minutes"]))
    return model, key, params, pct, r["metrics"]


# ---------- experiment folders ----------

def _dir(exp_id: str, base: Path) -> Path:
    return Path(base) / exp_id


def read_meta(exp_id: str, base: str | Path = RUNS_BASE) -> dict:
    p = _dir(exp_id, Path(base)) / "experiment.json"
    if not p.exists():
        raise FileNotFoundError(f"experiment '{exp_id}' not found")
    return json.loads(p.read_text(encoding="utf-8"))


def _write_meta(exp_id: str, base: Path, meta: dict) -> None:
    (_dir(exp_id, base) / "experiment.json").write_text(json.dumps(meta, indent=2),
                                                        encoding="utf-8")


def create_experiment(dataset_id: str, root: str | Path, keys: list[str],
                      base: str | Path = RUNS_BASE) -> str:
    """New experiment = (dataset, series set). All series must be LABELLED and exist."""
    base = Path(base)
    keys = list(keys)
    if not keys:
        raise ValueError("choose at least one series")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate series in the list")
    for key in keys:
        if not (Path(root) / "data" / key).exists():
            raise FileNotFoundError(f"series file not found: {key}")
    unlabelled = [k for k in keys
                  if not labels_for_series(Path(root) / "labels" / "combined_windows.json", k)[1]]
    if unlabelled:
        raise ValueError("final-mode experiments need labels; unlabelled series: "
                         + ", ".join(unlabelled))
    exp_id = make_exp_id(dataset_id, keys)
    _dir(exp_id, base).mkdir(parents=True, exist_ok=False)
    _write_meta(exp_id, base, {
        "exp_id": exp_id, "dataset_id": dataset_id, "root": str(root), "series": keys,
        "series_hash": series_set_hash(keys), "created": datetime.now().isoformat(),
    })
    return exp_id


def get_state(exp_id: str, base: str | Path = RUNS_BASE,
              legacy_dir: str | Path = LEGACY_DIR) -> str:
    if exp_id == LEGACY_ID:
        info = legacy_info(legacy_dir)
        if info is None:
            raise FileNotFoundError("legacy experiment not found")
        return info["state"]
    d = _dir(exp_id, Path(base))
    read_meta(exp_id, base)
    if (d / "FINAL_TEST_DONE").exists():
        return "final_done"
    if (d / "chosen_config.yaml").exists():
        return "frozen"
    if (d / "proposed_config.yaml").exists():
        return "tuned"
    return "created"


# ---------- legacy NAB-10 (read-only) ----------

def _marker_results_dir(text: str) -> str | None:
    try:
        return json.loads(text).get("results_dir")
    except (ValueError, AttributeError):
        m = re.search(r"results in (.+)", text)
        return m.group(1).strip() if m else None


def legacy_info(legacy_dir: str | Path = LEGACY_DIR, expected_sha: str = LEGACY_SHA256) -> dict | None:
    """The first NAB-10 experiment (made by tune.py / run_all.py / final_test.py). Read-only."""
    d = Path(legacy_dir)
    chosen = d / "chosen_config.yaml"
    if not chosen.exists():
        return None
    marker = d / "FINAL_TEST_DONE"
    sel = d / "selected_series.yaml"
    series = yaml.safe_load(sel.read_text(encoding="utf-8"))["series"] if sel.exists() else []
    sha = sha256_file(chosen)
    return {
        "exp_id": LEGACY_ID, "dataset_id": "nab", "root": LEGACY_ROOT, "series": series,
        "state": "final_done" if marker.exists() else "frozen", "locked": True, "legacy": True,
        "config_sha256": sha, "hash_ok": sha == expected_sha,
        "results_dir": _marker_results_dir(marker.read_text(encoding="utf-8"))
        if marker.exists() else None,
    }


def list_experiments(base: str | Path = RUNS_BASE,
                     legacy_dir: str | Path = LEGACY_DIR) -> list[dict]:
    out = []
    leg = legacy_info(legacy_dir)
    if leg:
        out.append(leg)
    base = Path(base)
    if base.exists():
        for p in sorted(base.glob("*/experiment.json")):
            meta = json.loads(p.read_text(encoding="utf-8"))
            state = get_state(meta["exp_id"], base)
            out.append({**meta, "state": state, "locked": state in ("frozen", "final_done"),
                        "legacy": False})
    return out


# ---------- tune / freeze ----------

def pool_grid(out: list[dict]) -> pd.DataFrame:
    """Pool per-series validation metrics per (model, params, pct) from summed counts."""
    groups: dict[tuple, list[dict]] = {}
    for o in out:
        groups.setdefault((o["model"], o["params"], o["pct"]), []).append(o["metrics"])
    rows = [{"model": m, "params": p, "pct": pct, **_flat(pool_events(ms))}
            for (m, p, pct), ms in groups.items()]
    return pd.DataFrame(rows)


def choose_config(df: pd.DataFrame, defaults: dict = DEFAULTS,
                  default_pct: float = DEFAULT_PCT) -> tuple[pd.DataFrame, dict]:
    """Best pooled validation F1 per model (NaN = 0, rounded to 2 decimals).
    Ties go to the config closest to the defaults (only a few windows: avoid overfitting)."""
    d = df.copy()
    d["f1_rank"] = d["f1"].fillna(0).round(2)
    d["dist_default"] = [
        int(json.loads(p) != defaults[m]) + int(pct != default_pct)
        for m, p, pct in zip(d["model"], d["params"], d["pct"], strict=True)
    ]
    d = d.sort_values(["model", "f1_rank", "dist_default"], ascending=[True, False, True],
                      kind="stable")
    chosen: dict = {}
    for model, g in d.groupby("model", sort=True):
        best = g.iloc[0]
        chosen[model] = {"params": json.loads(best["params"]), "pct": float(best["pct"])}
    chosen["alerts"] = dict(ALERTS)
    return d, chosen


def tune_experiment(exp_id: str, base: str | Path = RUNS_BASE, n_jobs: int = 1,
                    grid: dict | None = None, pcts: tuple | None = None) -> tuple[pd.DataFrame, dict]:
    """Validation-only grid search. Writes tuning_<ts>.csv and proposed_config.yaml.
    Allowed any number of times until the config is frozen. Never touches the test part."""
    base = Path(base)
    if get_state(exp_id, base) in ("frozen", "final_done"):
        raise PermissionError("config is frozen; tuning is closed for this experiment")
    meta = read_meta(exp_id, base)
    grid, pcts = grid or GRID, pcts or PCTS
    tasks = [(meta["root"], key, m, p, pct, "val", False, ALERTS)
             for m, plist in grid.items() for p in plist for pct in pcts for key in meta["series"]]
    raw = _par(n_jobs, _run, tasks)
    out = [{"model": m, "params": json.dumps(p, sort_keys=True), "pct": pct, "metrics": met}
           for m, _key, p, pct, met in raw]
    df, chosen = choose_config(pool_grid(out))
    d = _dir(exp_id, base)
    df.to_csv(d / f"tuning_{datetime.now():%Y%m%d_%H%M%S}.csv", index=False)
    chosen["tuned_on"] = "validation only, pooled over this experiment's series"
    (d / "proposed_config.yaml").write_text(yaml.safe_dump(chosen, sort_keys=True),
                                            encoding="utf-8")
    return df, chosen


def freeze_experiment(exp_id: str, base: str | Path = RUNS_BASE) -> str:
    """Copy proposed_config.yaml to chosen_config.yaml and record its SHA256."""
    base = Path(base)
    state = get_state(exp_id, base)
    if state in ("frozen", "final_done"):
        raise PermissionError("config is already frozen")
    if state != "tuned":
        raise ValueError("run tuning first")
    d = _dir(exp_id, base)
    shutil.copyfile(d / "proposed_config.yaml", d / "chosen_config.yaml")
    sha = sha256_file(d / "chosen_config.yaml")
    meta = read_meta(exp_id, base)
    meta.update(config_sha256=sha, frozen_at=datetime.now().isoformat())
    _write_meta(exp_id, base, meta)
    return sha


def verify_frozen(exp_id: str, base: str | Path = RUNS_BASE) -> bool:
    """True if chosen_config.yaml still matches the hash recorded at freeze time."""
    base = Path(base)
    meta = read_meta(exp_id, base)
    p = _dir(exp_id, base) / "chosen_config.yaml"
    return p.exists() and meta.get("config_sha256") == sha256_file(p)


# ---------- the single final test ----------

def run_final(exp_id: str, base: str | Path = RUNS_BASE,
              n_jobs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the TEST part once with the frozen config. Returns (per_series, pooled).

    Order matters: everything is computed in memory first; results and the marker are
    written only if it all succeeds. A crash leaves no test numbers and no marker.
    """
    base = Path(base)
    state = get_state(exp_id, base)
    if state == "final_done":
        raise PermissionError("final test already done for this experiment")
    if state != "frozen":
        raise ValueError("tune and freeze the config before the final test")
    if not verify_frozen(exp_id, base):
        raise PermissionError("chosen_config.yaml changed after it was frozen")

    d = _dir(exp_id, base)
    meta = read_meta(exp_id, base)
    cfg = yaml.safe_load((d / "chosen_config.yaml").read_text(encoding="utf-8"))
    missing = [m for m in MODELS if m not in cfg]
    if missing:
        raise ValueError(f"config is missing models: {missing}")
    alerts = cfg.get("alerts", ALERTS)

    tasks = [(meta["root"], key, m, cfg[m]["params"], cfg[m]["pct"], "test", True, alerts)
             for m in MODELS for key in meta["series"]]
    raw = _par(n_jobs, _run, tasks)

    per = pd.DataFrame([{"model": m, "series": key, **_flat(met)} for m, key, _p, _pct, met in raw])
    pooled = pd.DataFrame([
        {"model": m, **_flat(pool_events([met for mm, _k, _p, _pc, met in raw if mm == m]))}
        for m in MODELS
    ])

    res = d / "results" / f"TEST_{datetime.now():%Y%m%d_%H%M%S}"
    res.mkdir(parents=True, exist_ok=False)
    per.to_csv(res / "per_series.csv", index=False)
    pooled.to_csv(res / "table_a_pooled.csv", index=False)
    shutil.copyfile(d / "chosen_config.yaml", res / "chosen_config.yaml")
    (res / "meta.json").write_text(json.dumps(
        {"exp_id": exp_id, "config_sha256": meta["config_sha256"]}, indent=2), encoding="utf-8")
    (d / "FINAL_TEST_DONE").write_text(json.dumps({
        "done_at": datetime.now().isoformat(), "config_sha256": meta["config_sha256"],
        "results_dir": str(res)}, indent=2), encoding="utf-8")
    return per, pooled


def final_results(exp_id: str, base: str | Path = RUNS_BASE,
                  legacy_dir: str | Path = LEGACY_DIR) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Saved final results (per_series, pooled) or None if the final test is not done."""
    if exp_id == LEGACY_ID:
        info = legacy_info(legacy_dir)
        res = Path(info["results_dir"]) if info and info["results_dir"] else None
    else:
        marker = _dir(exp_id, Path(base)) / "FINAL_TEST_DONE"
        res = (Path(_marker_results_dir(marker.read_text(encoding="utf-8")) or "")
               if marker.exists() else None)
    if res is None or not (res / "table_a_pooled.csv").exists():
        return None
    return pd.read_csv(res / "per_series.csv"), pd.read_csv(res / "table_a_pooled.csv")

def latest_tuning(exp_id: str, base: str | Path = RUNS_BASE) -> pd.DataFrame | None:
    """Most recent tuning_*.csv of an experiment (None if never tuned)."""
    files = sorted(_dir(exp_id, Path(base)).glob("tuning_*.csv"))
    return pd.read_csv(files[-1]) if files else None


def read_config(exp_id: str, which: str = "chosen", base: str | Path = RUNS_BASE,
                legacy_dir: str | Path = LEGACY_DIR) -> dict | None:
    """'chosen' (frozen) or 'proposed' (after tuning) config; None if it does not exist."""
    if exp_id == LEGACY_ID:
        p = Path(legacy_dir) / "chosen_config.yaml" if which == "chosen" else None
    else:
        p = _dir(exp_id, Path(base)) / f"{which}_config.yaml"
    if p is None or not p.exists():
        return None
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def final_marker(exp_id: str, base: str | Path = RUNS_BASE,
                 legacy_dir: str | Path = LEGACY_DIR) -> dict | None:
    """Details of the single final run (hash, time, results folder), or None if not done."""
    if exp_id == LEGACY_ID:
        info = legacy_info(legacy_dir)
        if not info or info["state"] != "final_done":
            return None
        return {"config_sha256": info["config_sha256"], "results_dir": info["results_dir"],
                "done_at": None}
    p = _dir(exp_id, Path(base)) / "FINAL_TEST_DONE"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def final_display_table(pooled: pd.DataFrame) -> pd.DataFrame:
    """Pooled final results with readable columns (also what comparison_bars() expects)."""
    return pd.DataFrame({
        "model": pooled["model"],
        "windows": pooled["n_windows"],
        "caught": pooled["n_detected"],
        "missed": pooled["n_windows"] - pooled["n_detected"],
        "alerts": pooled["n_alerts"],
        "false_alarms": pooled["n_false_alarms"],
        "precision": pooled["precision"],
        "recall": pooled["recall"],
        "f1": pooled["f1"],
        "false_alarms_per_day": pooled["false_alarms_per_day"],
        "delay_minutes": pooled["delay_minutes"],
    })