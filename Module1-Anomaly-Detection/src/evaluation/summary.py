from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.events import pool_events
from src.preprocessing.split import time_split, windows_in_part
from src.timeutil import infer_step

Window = tuple[pd.Timestamp, pd.Timestamp]


def _pct(x: float) -> str:
    return "n/a" if x is None or np.isnan(x) else f"{x:.1%}"


def summarize_run(result: dict) -> dict:
    """Banner data for one run_one() result. Unlabelled runs get NO accuracy numbers."""
    m = result["metrics"]
    out = {
        "series": result["series"], "model": result["model"], "part": result["part"],
        "labelled": result["labelled"], "n_alerts": m["n_alerts"],
    }
    if result["labelled"]:
        n_w, caught = m["n_windows"], m["n_detected"]
        out.update(
            n_windows=n_w, caught=caught, missed=n_w - caught,
            false_alarms=m["n_false_alarms"], precision=m["precision"], recall=m["recall"],
            f1=m["f1"], false_alarms_per_day=m["false_alarms_per_day"],
            delay_minutes=m["delay_minutes"],
        )
        if n_w:
            out["headline"] = (f"{n_w} real windows: caught {caught}, missed {n_w - caught}; "
                               f"{m['n_false_alarms']} false alarms")
        else:
            out["headline"] = (f"Labelled, but no anomaly windows in this part; "
                               f"{m['n_alerts']} alerts (all false alarms)")
    else:
        out.update(n_windows=None, caught=None, missed=None, false_alarms=None,
                   alerts_per_day=m["alerts_per_day"], flagged_rate=m["flagged_rate"])
        out["headline"] = (f"No labels: {m['n_alerts']} alerts "
                           f"({_pct(m['flagged_rate'])} of scored rows flagged); "
                           "accuracy cannot be computed")
    return out


def summarize_many(results: list[dict]) -> dict:
    """Pool the LABELLED results (summed counts). Unlabelled ones are counted, not pooled."""
    labelled = [r for r in results if r["labelled"]]
    pooled = pool_events([r["metrics"] for r in labelled]) if labelled else None
    return {
        "n_series": len(results),
        "n_labelled": len(labelled),
        "n_unlabelled": len(results) - len(labelled),
        "pooled": pooled,
    }


def data_summary(df: pd.DataFrame, windows: list[Window], labelled: bool) -> dict:
    """What the Data page shows: size, interval, gaps, and windows per train/val/test part.

    df is the regularized series (columns value, interpolated, gap). A window crossing a
    split edge is counted in n_boundary of both neighbouring parts (it is not evaluated).
    """
    step = infer_step(df.index)
    parts = {}
    for name, part in zip(("train", "val", "test"), time_split(df), strict=True):
        inside, n_boundary = windows_in_part(windows, part)
        parts[name] = {
            "rows": len(part), "start": part.index[0], "end": part.index[-1],
            "n_windows": len(inside), "n_boundary": n_boundary,
        }
    return {
        "rows": len(df),
        "start": df.index[0],
        "end": df.index[-1],
        "step_minutes": step / pd.Timedelta(minutes=1),
        "gap_rows": int(df["gap"].sum()) if "gap" in df else 0,
        "interpolated_rows": int(df["interpolated"].sum()) if "interpolated" in df else 0,
        "labelled": labelled,
        "n_windows_total": len(windows) if labelled else None,
        "parts": parts,
    }