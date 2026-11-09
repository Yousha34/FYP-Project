from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.datasets.labels import labels_for_series
from src.evaluation.events import classify_alerts, false_alarm_list, window_table
from src.evaluation.summary import data_summary, summarize_many, summarize_run
from src.loaders.nab_loader import load_series
from src.pipeline import run_one
from src.preprocessing.clean import regularize

CHOSEN_PATH = Path("experiments/chosen_config.yaml")
MODELS = ("zscore", "iforest", "lof", "ocsvm")
FALLBACK = {
    "zscore": {},
    "iforest": {"n_estimators": 200},
    "lof": {"n_neighbors": 20},
    "ocsvm": {"nu": 0.02},
}
FALLBACK_PCT = 99.0
FALLBACK_ALERTS = {"k": 3, "n": 5, "cooldown_minutes": 15}
# (name, type, min, max, step) for the number inputs on the Explore page
PARAM_SPECS = {
    "zscore": [],
    "iforest": [("n_estimators", int, 50, 800, 50)],
    "lof": [("n_neighbors", int, 5, 100, 5)],
    "ocsvm": [("nu", float, 0.005, 0.2, 0.005)],
}
POOLED_COLUMNS = [
    "model", "series", "labelled", "windows", "caught", "missed", "alerts", "false_alarms",
    "precision", "recall", "f1", "false_alarms_per_day", "delay_minutes", "alerts_per_day",
]


def load_chosen(path: str | Path = CHOSEN_PATH) -> dict:
    """Frozen tuning config if it exists (used only as STARTING settings), else {}."""
    p = Path(path)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def default_settings(model: str, chosen: dict | None = None) -> dict:
    c = (chosen or {}).get(model)
    if c:
        return {"params": dict(c.get("params", {})), "pct": float(c.get("pct", FALLBACK_PCT))}
    return {"params": dict(FALLBACK[model]), "pct": FALLBACK_PCT}


def default_alert_settings(chosen: dict | None = None) -> dict:
    a = (chosen or {}).get("alerts")
    return {**FALLBACK_ALERTS, **a} if a else dict(FALLBACK_ALERTS)


def build_bundle(result: dict, df: pd.DataFrame) -> dict:
    """Everything the pages need from one run_one() result (validation part only).

    Labelled: alerts get kind 'true' (inside a real window) / 'false', plus window table and
    false-alarm list. Unlabelled: kind 'n/a', no window table, no false-alarm list.
    """
    scores = result["scores"]
    val = df.loc[scores.index]
    start, end = scores.index[0], scores.index[-1]
    alerts, windows = result["alerts"], result["windows"]
    if result["labelled"]:
        alerts_c = classify_alerts(windows, alerts, start, end)
        wt = window_table(windows, alerts["time"], start, end)
        fa = false_alarm_list(windows, alerts, start, end)
    else:
        alerts_c = alerts.assign(kind="n/a")
        wt = window_table([], [], start, end)
        fa = alerts_c.iloc[0:0]
    return {"result": result, "summary": summarize_run(result), "val": val,
            "alerts": alerts_c, "window_table": wt, "false_alarms": fa}


def run_bundle(
    root: str | Path, key: str, model: str, params: dict, pct: float, k: int, n: int,
    cool_minutes: int, df: pd.DataFrame | None = None,
) -> dict:
    """Run one model on the VALIDATION part (Explore mode never touches test)."""
    result = run_one(key, model, params=params, root=root, eval_on="val", pct=pct, k=k, n=n,
                     cool=pd.Timedelta(minutes=cool_minutes))
    if df is None:
        df = regularize(load_series(Path(root) / "data" / key))
    return build_bundle(result, df)


def display_window_table(wt: pd.DataFrame) -> pd.DataFrame:
    """Window table with a readable CAUGHT / MISSED status column."""
    out = wt.copy()
    out.insert(0, "status", ["CAUGHT" if d else "MISSED" for d in out["detected"]])
    return out.drop(columns=["detected"])


def pooled_table(results_by_model: dict[str, list[dict]]) -> pd.DataFrame:
    """One row per model. Accuracy columns pool LABELLED series only (summed counts);
    alerts / alerts_per_day cover all series. Accuracy columns are NaN if nothing is labelled."""
    nan = float("nan")
    rows = []
    for model, results in results_by_model.items():
        s = summarize_many(results)
        p = s["pooled"]
        n_alerts = sum(r["metrics"]["n_alerts"] for r in results)
        days = sum(r["metrics"]["days"] for r in results)
        row = dict.fromkeys(POOLED_COLUMNS, nan)
        row.update(model=model, series=s["n_series"], labelled=s["n_labelled"], alerts=n_alerts,
                   alerts_per_day=n_alerts / days if days > 0 else nan)
        if p:
            row.update(
                windows=p["n_windows"], caught=p["n_detected"],
                missed=p["n_windows"] - p["n_detected"], false_alarms=p["n_false_alarms"],
                precision=p["precision"], recall=p["recall"], f1=p["f1"],
                false_alarms_per_day=p["false_alarms_per_day"], delay_minutes=p["delay_minutes"],
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=POOLED_COLUMNS)


def window_matrix(bundles: dict[str, dict]) -> pd.DataFrame:
    """Real windows (rows) x models (columns): 'MISSED' or 'caught (+N min)'.
    All bundles must come from the same series and part."""
    models = list(bundles)
    if not models:
        return pd.DataFrame(columns=["window_start", "window_end"])
    out = bundles[models[0]]["window_table"][["window_start", "window_end"]].copy()
    for m in models:
        wt = bundles[m]["window_table"]
        out[m] = [
            f"caught (+{dm:g} min)" if d else "MISSED"
            for d, dm in zip(wt["detected"], wt["delay_minutes"], strict=True)
        ]
    return out.reset_index(drop=True)

def series_coverage(root: str | Path, keys: list[str]) -> pd.DataFrame:
    """Per series: rows and how many real windows fall fully inside validation and test.
    Used before creating a final-mode experiment (0 windows in a part = nothing to measure)."""
    rows = []
    for key in keys:
        df = regularize(load_series(Path(root) / "data" / key))
        windows, labelled = labels_for_series(Path(root) / "labels" / "combined_windows.json",
                                              key)
        parts = data_summary(df, windows, labelled)["parts"]
        rows.append({"series": key, "labelled": labelled, "rows": len(df),
                     "val_windows": parts["val"]["n_windows"],
                     "test_windows": parts["test"]["n_windows"]})
    return pd.DataFrame(rows, columns=["series", "labelled", "rows", "val_windows",
                                       "test_windows"])