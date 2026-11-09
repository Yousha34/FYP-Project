from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

Window = tuple[pd.Timestamp, pd.Timestamp]

# Where the labels came from. "none" = unlabelled (no F1/precision/recall allowed downstream).
# "label_column" / "windows_csv" with an empty list = labelled, but no anomalies.
SOURCES = ("none", "label_column", "windows_csv")


def _utc(x) -> pd.Timestamp:
    ts = pd.Timestamp(x)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def merge_windows(windows: list[Window]) -> list[Window]:
    """Sort windows, reject start > end, merge overlapping or touching ones."""
    out: list[Window] = []
    for s, e in sorted(((_utc(s), _utc(e)) for s, e in windows), key=lambda w: w[0]):
        if s > e:
            raise ValueError(f"window start {s} is after its end {e}")
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def point_labels_to_windows(labels: pd.Series) -> list[Window]:
    """0/1 label per timestamp -> one window per run of consecutive 1 rows.

    Window = (timestamp of first 1 row, timestamp of last 1 row), inclusive, UTC.
    Raises ValueError if any label is not 0/1 (NaN included).
    """
    lab = labels.astype(float)
    if lab.isna().any() or not lab.isin([0.0, 1.0]).all():
        raise ValueError("labels must contain only 0 or 1 (no blanks)")
    on = (lab.to_numpy() == 1.0).astype(int)
    if not on.any():
        return []
    d = np.diff(np.concatenate([[0], on, [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    idx = pd.DatetimeIndex(labels.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return [(idx[s], idx[e]) for s, e in zip(starts, ends, strict=True)]


def windows_from_label_column(csv_path: str | Path) -> list[Window]:
    """Read a CSV with columns timestamp,label (+ others) and return its windows.

    Same row handling as the loader: sorted by time, duplicate timestamps -> first kept.
    """
    df = pd.read_csv(csv_path)
    for col in ("timestamp", "label"):
        if col not in df.columns:
            raise ValueError(f"column '{col}' not found in {csv_path}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp", kind="stable")
    df = df[~df["timestamp"].duplicated(keep="first")]
    return point_labels_to_windows(df.set_index("timestamp")["label"])


def parse_windows_csv(csv_path: str | Path) -> list[Window]:
    """CSV with columns start,end -> sorted, merged, UTC windows."""
    df = pd.read_csv(csv_path)
    for col in ("start", "end"):
        if col not in df.columns:
            raise ValueError(f"column '{col}' not found in {csv_path}")
    if df[["start", "end"]].isna().any().any():
        raise ValueError("windows CSV has blank start/end values")
    starts = pd.to_datetime(df["start"], utc=True)
    ends = pd.to_datetime(df["end"], utc=True)
    return merge_windows(list(zip(starts, ends, strict=True)))


def resolve_labels(
    series_csv: str | Path, windows_csv: str | Path | None = None
) -> tuple[list[Window], str]:
    """Decide where labels come from. Priority: windows CSV > 'label' column > none.

    Returns (windows, source). source == "none" means UNLABELLED: windows is [] but that
    does NOT mean "no anomalies"; callers must not compute precision/recall/F1.
    """
    if windows_csv is not None:
        return parse_windows_csv(windows_csv), "windows_csv"
    cols = pd.read_csv(series_csv, nrows=0).columns
    if "label" in cols:
        return windows_from_label_column(series_csv), "label_column"
    return [], "none"

def labels_for_series(labels_json: str | Path, key: str) -> tuple[list[Window], bool]:
    """NAB-layout labels for one series -> (windows, labelled).

    labelled=True : key is in the JSON (an empty list means 'labelled, zero anomalies').
    labelled=False: key missing or JSON file missing -> UNLABELLED (no F1/precision/recall).
    Windows are returned as stored (UTC, not merged), same as the NAB loader.
    """
    p = Path(labels_json)
    if not p.exists():
        return [], False
    data = json.loads(p.read_text(encoding="utf-8"))
    if key not in data:
        return [], False
    return [(_utc(s), _utc(e)) for s, e in data[key]], True