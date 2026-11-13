from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.labels import labels_for_series
from src.evaluation.events import drop_alerts_in_windows, evaluate_events, pool_events
from src.experiments.generalization import load_split
from src.experiments.runs import ALERTS, LEGACY_ID, legacy_info, read_config
from src.features.build import build_features
from src.loaders.nab_loader import load_series
from src.pipeline import DETECTORS
from src.preprocessing.clean import regularize
from src.preprocessing.split import (
    drop_anomaly_rows,
    normal_mask,
    split_windows,
    time_split,
)
from src.scoring.alerts import build_alerts
from src.scoring.threshold import calibrate_threshold

FIT_FRAC, CAL_FRAC = 0.30, 0.15
EVAL_START = 0.45  # explicit, so float rounding of 0.30 + 0.15 never moves the cut by a row
MODELS = ("zscore", "iforest", "lof", "ocsvm")
T_MODELS = ("iforest", "lof", "ocsvm")  # zscore has nothing to transfer
TRAIN_CAP = {"iforest": 3000, "lof": 3000, "ocsvm": 800}  # rows per source series (policy T)
ART, TWEETS = "artificialWithAnomaly", "realTweets"
TOL = 0.10
SUBSETS = {
    "all": lambda d: d,
    "real": lambda d: d[d["category"] != ART],
    "no_tweets": lambda d: d[~d["category"].isin([ART, TWEETS])],
}
HOLDOUT_MODELS = ("zscore", "iforest")  # predeclared: only candidates that did not fail on selection


# ---------- helpers ----------

def _prepare(root: str | Path, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = regularize(load_series(Path(root) / "data" / key))
    return df, build_features(df)


def _layout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    i1, i2 = int(n * FIT_FRAC), int(n * EVAL_START)
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


def _score(det, model: str, df: pd.DataFrame, feats: pd.DataFrame,
           part: pd.DataFrame) -> pd.Series:
    if model == "zscore":  # needs the full regular grid, past-only
        return pd.Series(det.score(df), index=df.index).loc[part.index]
    fp = feats[(feats.index >= part.index[0]) & (feats.index <= part.index[-1])]
    if fp.empty:
        return pd.Series(np.nan, index=part.index)
    return pd.Series(det.score(fp), index=fp.index).reindex(part.index)


def _threshold(scores: np.ndarray, normal: np.ndarray, pct: float) -> float:
    if not np.isfinite(scores[normal]).any():
        return float("nan")
    return calibrate_threshold(scores, normal, pct)


def _even(f: pd.DataFrame, cap: int) -> pd.DataFrame:
    if len(f) <= cap:
        return f
    return f.iloc[np.linspace(0, len(f) - 1, cap).astype(int)]


# ---------- policy A: adapt on the series' own unlabelled prefix (NO labels used) ----------

def fit_adapt(df: pd.DataFrame, feats: pd.DataFrame, model: str, params: dict, pct: float):
    """Returns (detector, threshold, eval_df).

    Fits on the first 30%, calibrates the threshold on the next 15%
    (all rows, no label mask), and evaluates on the final 55%.

    Reads no labels.
    """
    _, cal_df, eval_df = _layout(df)
    f_fit = feats[feats.index < cal_df.index[0]]
    if len(f_fit) < 10:
        raise ValueError(f"too few fit rows ({len(f_fit)}) for policy A")
    det = DETECTORS[model](**params).fit(f_fit)
    cal = _score(det, model, df, feats, cal_df).to_numpy()
    return det, _threshold(cal, np.ones(len(cal), dtype=bool), pct), eval_df


# ---------- policy T: transfer a model fitted on the source series (NAB-10) ----------

def load_source(root: str | Path, keys: list[str]) -> list[dict]:
    out = []
    for key in keys:
        df, feats = _prepare(root, key)
        windows, _ = labels_for_series(Path(root) / "labels" / "combined_windows.json", key)
        _, val_df, _ = time_split(df)
        out.append({"key": key, "df": df, "feats": feats, "val_df": val_df, "windows": windows})
    return out


def fit_transfer(source: list[dict], model: str, params: dict, pct: float):
    """Returns (detector, threshold, feature columns). Uses only the TRAIN and VALIDATION parts
    of the source series (anomaly rows dropped from train; threshold from normal val rows)."""
    parts = []
    for s in source:
        f = s["feats"][s["feats"].index < s["val_df"].index[0]]
        parts.append(_even(drop_anomaly_rows(f, s["windows"]), TRAIN_CAP[model]))
    cols = list(parts[0].columns)
    for s, p in zip(source, parts, strict=True):
        if list(p.columns) != cols:
            raise ValueError(f"{s['key']}: feature columns differ from the other source series")
    det = DETECTORS[model](**params).fit(pd.concat(parts))
    scores, normals = [], []
    for s in source:
        scores.append(_score(det, model, s["df"], s["feats"], s["val_df"]).to_numpy())
        normals.append(normal_mask(s["val_df"], s["windows"]).to_numpy())
    return det, _threshold(np.concatenate(scores), np.concatenate(normals), pct), cols


# ---------- evaluation (the only place labels are read) ----------

def evaluate_target(det, thr: float, model: str, df: pd.DataFrame, feats: pd.DataFrame,
                    eval_df: pd.DataFrame, key: str, root: str | Path, alerts_cfg: dict) -> dict:
    scores = _score(det, model, df, feats, eval_df)
    al = build_alerts(scores, thr, alerts_cfg["k"], alerts_cfg["n"],
                      pd.Timedelta(minutes=alerts_cfg["cooldown_minutes"]))
    windows, _ = labels_for_series(Path(root) / "labels" / "combined_windows.json", key)
    inside, boundary = split_windows(windows, eval_df)
    al, _ = drop_alerts_in_windows(al, boundary)
    m = evaluate_events(inside, al["time"], eval_df.index[0], eval_df.index[-1])
    m["n_boundary"] = len(boundary)
    return m


def _row(policy: str, model: str, key: str, thr: float, m: dict) -> dict:
    keep = ("n_windows", "n_detected", "n_alerts", "n_true_alerts", "n_false_alarms", "days",
            "precision", "recall", "f1", "false_alarms_per_day", "delay_minutes", "n_boundary")
    return {"policy": policy, "model": model, "series": key, "category": key.split("/")[0],
            "threshold": thr, **{k: m[k] for k in keep}, "delays": json.dumps(m["delays_minutes"])}


def _run_group(split: dict, group: str, nab_root: str | Path, cfg: dict,
               models: tuple = MODELS, progress=None, policies: tuple = ("A", "T")) -> pd.DataFrame:
    keys = split[group]
    alerts_cfg = cfg.get("alerts", ALERTS)
    targets = {k: _prepare(nab_root, k) for k in keys}
    use_t = "T" in policies and any(m in T_MODELS for m in models)
    source = load_source(nab_root, split["source"]) if use_t else []
    rows = []
    for model in models:
        params, pct = cfg[model]["params"], cfg[model]["pct"]
        if progress:
            progress(f"{group}: {model}")
        if use_t and model in T_MODELS:
            det, thr, cols = fit_transfer(source, model, params, pct)
            for key, (df, feats) in targets.items():
                if list(feats.columns) != cols:
                    raise ValueError(f"{key}: feature columns differ from the source series")
                eval_df = _layout(df)[2]
                m = evaluate_target(det, thr, model, df, feats, eval_df, key, nab_root, alerts_cfg)
                rows.append(_row("T", model, key, thr, m))
        if "A" in policies:
            for key, (df, feats) in targets.items():
                det, thr, eval_df = fit_adapt(df, feats, model, params, pct)
                m = evaluate_target(det, thr, model, df, feats, eval_df, key, nab_root, alerts_cfg)
                rows.append(_row("A", model, key, thr, m))
    return pd.DataFrame(rows)


# ---------- pooling and verdict ----------

def _pool(df: pd.DataFrame) -> dict:
    dicts = [{"n_windows": int(r.n_windows), "n_detected": int(r.n_detected),
              "n_alerts": int(r.n_alerts), "n_true_alerts": int(r.n_true_alerts),
              "days": float(r.days), "delays_minutes": json.loads(r.delays)}
             for r in df.itertuples()]
    p = pool_events(dicts)
    return {k: v for k, v in p.items() if k != "delays_minutes"}


def pooled_table(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (policy, model), g in per.groupby(["policy", "model"], sort=True):
        for name, pick in SUBSETS.items():
            sub = pick(g)
            if not sub.empty:
                rows.append({"subset": name, "policy": policy, "model": model,
                             "series": len(sub), **_pool(sub)})
    return pd.DataFrame(rows)


def _num(x) -> float:
    return 0.0 if x is None or pd.isna(x) else float(x)


def verdict_table(pooled: pd.DataFrame, tol: float = TOL) -> pd.DataFrame:
    """candidate (policy, model) vs the baseline A+zscore, on 'real' and 'no_tweets'.
    Pass = pooled F1 >= baseline AND false alarms/day <= baseline * (1 + tol)."""
    base = pooled[(pooled["policy"] == "A") & (pooled["model"] == "zscore")].set_index("subset")
    rows = []
    for (policy, model), g in pooled.groupby(["policy", "model"], sort=True):
        if (policy, model) == ("A", "zscore"):
            continue
        g = g.set_index("subset")
        ok, shown = {}, {}
        for s in ("real", "no_tweets"):
            if s not in g.index or s not in base.index:
                ok[s] = False
                continue
            f_c, f_b = _num(g.at[s, "f1"]), _num(base.at[s, "f1"])
            a_c = _num(g.at[s, "false_alarms_per_day"])
            a_b = _num(base.at[s, "false_alarms_per_day"])
            ok[s] = bool(f_c >= f_b - 1e-12 and a_c <= a_b * (1 + tol) + 1e-12)
            shown[s] = (f_c, f_b, a_c, a_b)
        n_ok = sum(ok.values())
        rows.append({
            "policy": policy, "model": model, "real_ok": ok["real"],
            "no_tweets_ok": ok["no_tweets"],
            "verdict": "supported" if n_ok == 2 else "mixed" if n_ok == 1 else "not supported",
            "f1_real": shown.get("real", (None,) * 4)[0],
            "base_f1_real": shown.get("real", (None,) * 4)[1],
            "fa_real": shown.get("real", (None,) * 4)[2],
            "base_fa_real": shown.get("real", (None,) * 4)[3],
        })
    return pd.DataFrame(rows)


# ---------- public: SELECTION set only ----------

def run_selection(split_path: str | Path, nab_root: str | Path = "data/raw/NAB",
                  models: tuple = MODELS, progress=None):
    """Runs the policies on the SELECTION group. The holdout group is never touched here.
    Writes per_series.csv, pooled.csv, verdict.csv next to the split. Can be repeated."""
    split = load_split(split_path)
    cfg = read_config(LEGACY_ID)
    if cfg is None:
        raise FileNotFoundError("frozen nab10_v1 config not found")
    per = _run_group(split, "selection", nab_root, cfg, models, progress, policies=("A",))
    pooled = pooled_table(per)
    verdict = verdict_table(pooled)
    out = Path(split_path).parent / f"selection_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    per.to_csv(out / "per_series.csv", index=False)
    pooled.to_csv(out / "pooled.csv", index=False)
    verdict.to_csv(out / "verdict.csv", index=False)
    (out / "meta.json").write_text(json.dumps(
        {"split_sha256": split["sha256"], "config": cfg, "models": list(models),
         "policies": ["A"], "layout": {"fit": FIT_FRAC, "cal": CAL_FRAC, "eval_from": EVAL_START}},
        indent=2, default=str), encoding="utf-8")
    return per, pooled, verdict


def run_holdout(split_path: str | Path, nab_root: str | Path = "data/raw/NAB",
                models: tuple = HOLDOUT_MODELS, cfg: dict | None = None, progress=None):
    """ONE-TIME evaluation on the HOLDOUT group (policy A only). Writes holdout_<ts>/ and a
    HOLDOUT_DONE marker next to the split; a second call raises. Everything is computed in memory
    first: a crash leaves no results and no marker. `cfg` is for tests; normally the frozen
    nab10_v1 config is used and its hash is verified."""
    split_path = Path(split_path)
    d = split_path.parent
    if (d / "HOLDOUT_DONE").exists():
        raise PermissionError("holdout was already evaluated for this split")
    models = tuple(models)
    if "zscore" not in models:
        raise ValueError("the baseline (zscore) must be included")
    split = load_split(split_path)
    if not list(d.glob("selection_*/verdict.csv")):
        raise ValueError("run the selection set first: the candidate must be chosen there")
    if cfg is None:
        info = legacy_info()
        if info is None or not info["hash_ok"]:
            raise PermissionError("frozen nab10_v1 config is missing or has changed")
        cfg = read_config(LEGACY_ID)

    per = _run_group(split, "holdout", nab_root, cfg, models, progress, policies=("A",))
    pooled = pooled_table(per)
    verdict = verdict_table(pooled)

    out = d / f"holdout_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    per.to_csv(out / "per_series.csv", index=False)
    pooled.to_csv(out / "pooled.csv", index=False)
    verdict.to_csv(out / "verdict.csv", index=False)
    meta = {"split_sha256": split["sha256"], "config": cfg, "models": list(models),
            "policies": ["A"],
            "layout": {"fit": FIT_FRAC, "cal": CAL_FRAC, "eval_from": EVAL_START}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    (d / "HOLDOUT_DONE").write_text(json.dumps(
        {"done_at": datetime.now().isoformat(), "results_dir": str(out),
         "split_sha256": split["sha256"], "models": list(models)}, indent=2), encoding="utf-8")
    return per, pooled, verdict