from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.labels import labels_for_series
from src.evaluation.events import (
    alert_summary,
    drop_alerts_in_windows,
    evaluate_events,
    pool_events,
)
from src.experiments.runs import series_set_hash
from src.features.build import build_features
from src.learning.registry import activate, jsonable, save_version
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

LEARN_BASE = Path("experiments/learning")
N_CHUNKS = 5
N_ROUNDS = 3
LEARNABLE = ("iforest", "lof", "ocsvm")  # zscore is stateless: nothing to learn
TOL = 0.10  # false alarms / alerts per day may be at most 10% above the champion
BAND = (0.001, 0.03)  # unlabelled gate: flagged rate must lie in this band
ALERTS = {"k": 3, "n": 5, "cooldown_minutes": 15}
NAN = float("nan")

HISTORY_COLUMNS = [
    "round", "champion_version", "decision", "reason", "train_chunks", "gate_chunk",
    "report_chunk", "train_end", "gate_start", "gate_end", "report_start", "report_end",
    "gate_champion_f1", "gate_challenger_f1", "gate_champion_fa_per_day",
    "gate_challenger_fa_per_day", "windows", "caught", "missed", "false_alarms", "precision",
    "recall", "f1", "false_alarms_per_day", "delay_minutes", "alerts", "alerts_per_day",
    "labelled_series", "unlabelled_series",
]


# ---------- gate ----------

def _num(x, default: float = 0.0) -> float:
    return default if x is None or pd.isna(x) else float(x)


def gate_decision(champ: dict, chall: dict, labelled: bool, tol: float = TOL,
                  band: tuple = BAND) -> tuple[bool, str]:
    """Rule fixed in advance. Returns (challenger accepted?, reason).

    labelled  : pooled gate F1 >= champion's AND false alarms/day <= champion's * (1 + tol).
                0 real windows in the gate chunk -> champion kept (F1 cannot be compared).
    unlabelled: flagged rate inside `band` AND alerts/day <= champion's * (1 + tol). Unverified.
    """
    if labelled:
        if champ["n_windows"] == 0:
            return False, ("rejected: no real windows in the gate chunk, so F1 cannot be "
                           "compared; champion kept")
        f_c, f_n = _num(champ["f1"]), _num(chall["f1"])
        a_c, a_n = _num(champ["false_alarms_per_day"]), _num(chall["false_alarms_per_day"])
        limit = a_c * (1 + tol)
        ok = f_n >= f_c - 1e-12 and a_n <= limit + 1e-12
        text = (f"challenger F1 {f_n:.3f} vs champion {f_c:.3f}; false alarms/day "
                f"{a_n:.3f} vs {a_c:.3f} (limit {limit:.3f})")
        return ok, ("accepted: " if ok else "rejected: ") + text
    fr = chall["flagged_rate"]
    in_band = not pd.isna(fr) and band[0] <= fr <= band[1]
    a_c, a_n = _num(champ["alerts_per_day"]), _num(chall["alerts_per_day"])
    limit = a_c * (1 + tol)
    ok = in_band and a_n <= limit + 1e-12
    text = (f"UNVERIFIED (no labels): challenger flagged rate {_num(fr):.4f} "
            f"(band {band[0]}-{band[1]}); alerts/day {a_n:.3f} vs {a_c:.3f} (limit {limit:.3f})")
    return ok, ("accepted: " if ok else "rejected: ") + text


def pool_unlabelled(ms: list[dict]) -> dict:
    n_alerts = sum(m["n_alerts"] for m in ms)
    days = sum(m["days"] for m in ms)
    n_scored = sum(m["n_scored"] for m in ms)
    n_flagged = sum(m["n_flagged"] for m in ms)
    return {"labelled": False, "n_alerts": n_alerts, "days": days,
            "alerts_per_day": n_alerts / days if days > 0 else NAN,
            "n_scored": n_scored, "n_flagged": n_flagged,
            "flagged_rate": n_flagged / n_scored if n_scored else NAN}


def pool_round(results: list[dict]) -> tuple[dict | None, dict | None]:
    """(pooled labelled metrics, pooled unlabelled metrics) of per-series eval results."""
    lab = [r["metrics"] for r in results if r["labelled"]]
    unl = [r["metrics"] for r in results if not r["labelled"]]
    return (pool_events(lab) if lab else None), (pool_unlabelled(unl) if unl else None)


# ---------- one series ----------

def prepare_series(root: str | Path, key: str) -> dict:
    """Load a series and keep ONLY the first 80% (train+val part); the test part is dropped.
    The 80% is cut into N_CHUNKS equal chunks by row position. Features use past values only."""
    root = Path(root)
    df = regularize(load_series(root / "data" / key))
    windows, labelled = labels_for_series(root / "labels" / "combined_windows.json", key)
    train, val, _ = time_split(df)
    dev = pd.concat([train, val])
    n = len(dev)
    if n < N_CHUNKS * 50:
        raise ValueError(f"{key}: only {n} rows in the learning part; need at least "
                         f"{N_CHUNKS * 50}")
    edges = [round(i * n / N_CHUNKS) for i in range(N_CHUNKS + 1)]
    return {"key": key, "dev": dev, "feats": build_features(dev), "windows": windows,
            "labelled": labelled, "edges": edges}


def chunk_df(sd: dict, i: int) -> pd.DataFrame:
    return sd["dev"].iloc[sd["edges"][i] : sd["edges"][i + 1]]


def fit_version(sd: dict, model: str, params: dict, n_chunks: int):
    """Fit a fresh model on chunks 0..n_chunks-1 (anomaly-window rows removed if labelled)."""
    last = sd["dev"].index[sd["edges"][n_chunks] - 1]
    f = sd["feats"]
    f = drop_anomaly_rows(f[f.index <= last], sd["windows"])
    if len(f) < 10:
        raise ValueError(f"{sd['key']}: too few training rows ({len(f)})")
    return DETECTORS[model](**params).fit(f), len(f)


def score_chunk(det, sd: dict, i: int) -> pd.Series:
    cdf = chunk_df(sd, i)
    f = sd["feats"]
    fp = f[(f.index >= cdf.index[0]) & (f.index <= cdf.index[-1])]
    if fp.empty:
        return pd.Series(np.nan, index=cdf.index)
    return pd.Series(det.score(fp), index=fp.index).reindex(cdf.index)


def eval_on_chunk(det, sd: dict, cal_i: int, eval_i: int, pct: float, alerts: dict) -> dict:
    """Threshold from the NORMAL rows of chunk cal_i; alerts + metrics on chunk eval_i."""
    cal_df = chunk_df(sd, cal_i)
    cal = score_chunk(det, sd, cal_i)
    normal = normal_mask(cal_df, sd["windows"]).to_numpy()
    thr = (calibrate_threshold(cal.to_numpy(), normal, pct)
           if np.isfinite(cal.to_numpy()[normal]).any() else NAN)
    ev_df = chunk_df(sd, eval_i)
    scores = cal if eval_i == cal_i else score_chunk(det, sd, eval_i)
    al = build_alerts(scores, thr, alerts["k"], alerts["n"],
                      pd.Timedelta(minutes=alerts["cooldown_minutes"]))
    start, end = ev_df.index[0], ev_df.index[-1]
    n_boundary = 0
    if sd["labelled"]:
        inside, boundary = split_windows(sd["windows"], ev_df)
        n_boundary = len(boundary)
        al, _ = drop_alerts_in_windows(al, boundary)
        m = evaluate_events(inside, al["time"], start, end)
    else:
        m = alert_summary(al["time"], scores, thr, start, end)
    return {"labelled": sd["labelled"], "metrics": m, "threshold": thr, "n_boundary": n_boundary}


# ---------- history rows ----------

def _report_cols(results: list[dict]) -> dict:
    lab, _ = pool_round(results)
    n_alerts = sum(r["metrics"]["n_alerts"] for r in results)
    days = sum(r["metrics"]["days"] for r in results)
    row = dict.fromkeys(
        ["windows", "caught", "missed", "false_alarms", "precision", "recall", "f1",
         "false_alarms_per_day", "delay_minutes"], NAN)
    if lab:
        row.update(windows=lab["n_windows"], caught=lab["n_detected"],
                   missed=lab["n_windows"] - lab["n_detected"],
                   false_alarms=lab["n_false_alarms"], precision=lab["precision"],
                   recall=lab["recall"], f1=lab["f1"],
                   false_alarms_per_day=lab["false_alarms_per_day"],
                   delay_minutes=lab["delay_minutes"])
    n_lab = sum(1 for r in results if r["labelled"])
    row.update(alerts=n_alerts, alerts_per_day=n_alerts / days if days > 0 else NAN,
               labelled_series=n_lab, unlabelled_series=len(results) - n_lab)
    return row


# ---------- the run ----------

def run_learning(
    root: str | Path, keys: list[str], model: str, params: dict, pct: float,
    alerts: dict | None = None, dataset_id: str = "nab", base: str | Path = LEARN_BASE,
    progress=None, feedback: dict | None = None,
) -> dict:
    """Rolling rounds on the first 80% of each series (test part never touched).

    Round r: challenger trained on chunks 1..r; gate chunk r+1; report chunk r+2.
    Round 1 has no gate (its model becomes the first champion). Champion/challenger decision is
    pooled over all series. Every version is saved in the registry; active.txt = final champion.
    """
    if model not in LEARNABLE:
        raise ValueError(f"'{model}' has no training step; choose from {LEARNABLE}")
    keys = list(keys)
    if not keys:
        raise ValueError("choose at least one series")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate series in the list")
    alerts = {**ALERTS, **(alerts or {})}
    series = {key: prepare_series(root, key) for key in keys}

    run_id = f"learn_{dataset_id}_{series_set_hash(keys)}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(base) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    first = series[keys[0]]
    config = {"run_id": run_id, "dataset_id": dataset_id, "root": str(root), "series": keys,
              "model": model, "params": params, "pct": pct, "alerts": alerts,
              "n_chunks": N_CHUNKS, "n_rounds": N_ROUNDS, "created": datetime.now().isoformat()}
    if feedback:
        config["feedback"] = feedback
    (run_dir / "config.json").write_text(json.dumps(jsonable(config), indent=2), encoding="utf-8")

    rows, rounds = [], []
    champions: dict = {}
    champ_version = 0
    for r in range(1, N_ROUNDS + 1):
        gate_i, rep_i = r, r + 1
        if progress:
            progress(r - 1, N_ROUNDS, f"round {r}: training on chunks 1-{r}")
        chall, n_rows = {}, {}
        for key, sd in series.items():
            chall[key], n_rows[key] = fit_version(sd, model, params, r)

        gate_champ = gate_chall = None
        if r == 1:
            accepted, decision = True, "initial"
            reason = "first model becomes the champion (no gate in round 1)"
        else:
            g_champ = [eval_on_chunk(champions[k], series[k], gate_i, gate_i, pct, alerts)
                       for k in keys]
            g_chall = [eval_on_chunk(chall[k], series[k], gate_i, gate_i, pct, alerts)
                       for k in keys]
            (lab_c, unl_c), (lab_n, unl_n) = pool_round(g_champ), pool_round(g_chall)
            if lab_c is not None:
                accepted, reason = gate_decision(lab_c, lab_n, labelled=True)
                gate_champ, gate_chall = lab_c, lab_n
            else:
                accepted, reason = gate_decision(unl_c, unl_n, labelled=False)
            decision = "accepted" if accepted else "rejected"

        parent_version = champ_version or None  # the champion this version competed against
        if accepted:
            champions, champ_version = chall, r
        save_version(run_dir, r, chall, {
            "version": r, "round": r, "model": model, "params": params, "pct": pct,
            "trained_on_chunks": f"C1-C{r}", "n_train_rows": n_rows, "decision": decision,
            "reason": reason, "became_champion": accepted, "series": keys,
            "parent_version": parent_version, "n_train_chunks": r,
            "gate_chunk": None if r == 1 else gate_i + 1,  # 1-based: C{gate_i + 1}
            "feedback": feedback,
            "promotion": {"rule": "gate_decision", "decision": decision, "reason": reason}})

        report = {k: eval_on_chunk(champions[k], series[k], gate_i, rep_i, pct, alerts)
                  for k in keys}
        results = list(report.values())
        row = {
            "round": r, "champion_version": champ_version, "decision": decision,
            "reason": reason, "train_chunks": f"C1-C{r}", "gate_chunk": f"C{gate_i + 1}",
            "report_chunk": f"C{rep_i + 1}",
            "train_end": first["dev"].index[first["edges"][r] - 1],
            "gate_start": chunk_df(first, gate_i).index[0],
            "gate_end": chunk_df(first, gate_i).index[-1],
            "report_start": chunk_df(first, rep_i).index[0],
            "report_end": chunk_df(first, rep_i).index[-1],
            "gate_champion_f1": gate_champ["f1"] if gate_champ else NAN,
            "gate_challenger_f1": gate_chall["f1"] if gate_chall else NAN,
            "gate_champion_fa_per_day": gate_champ["false_alarms_per_day"] if gate_champ else NAN,
            "gate_challenger_fa_per_day": (gate_chall["false_alarms_per_day"]
                                           if gate_chall else NAN),
            **_report_cols(results),
        }
        rows.append(row)
        rounds.append({"round": r, "decision": decision, "accepted": accepted, "reason": reason,
                       "champion_version": champ_version, "report": {
                           k: v["metrics"] for k, v in report.items()}})

    activate(run_dir, champ_version, action="run_end", reason="final champion of the run")
    history = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    history.to_csv(run_dir / "history.csv", index=False)
    chunks = {k: [[str(chunk_df(sd, i).index[0]), str(chunk_df(sd, i).index[-1])]
                  for i in range(N_CHUNKS)] for k, sd in series.items()}
    (run_dir / "rounds.json").write_text(
        json.dumps(jsonable({"rounds": rounds, "chunks": chunks}), indent=2), encoding="utf-8")
    if progress:
        progress(N_ROUNDS, N_ROUNDS, "done")
    return {"run_id": run_id, "run_dir": str(run_dir), "history": history, "rounds": rounds}


# ---------- reading saved runs ----------

def list_runs(base: str | Path = LEARN_BASE) -> list[dict]:
    base = Path(base)
    if not base.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(base.glob("*/config.json"))]


def read_run(run_id: str, base: str | Path = LEARN_BASE) -> tuple[dict, pd.DataFrame, dict]:
    d = Path(base) / run_id
    config = json.loads((d / "config.json").read_text(encoding="utf-8"))
    history = pd.read_csv(d / "history.csv")
    detail = json.loads((d / "rounds.json").read_text(encoding="utf-8"))
    return config, history, detail