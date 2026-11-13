from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def series_key(csv_path: str | Path) -> str:
    """'.../data/realAWSCloudwatch/x.csv' -> 'realAWSCloudwatch/x.csv' (key in labels json)."""
    p = Path(csv_path)
    return f"{p.parent.name}/{p.name}"


def load_series(csv_path: str | Path) -> pd.DataFrame:
    """Return DataFrame indexed by UTC timestamp with column 'value'.

    Sorted by time. Duplicate timestamps: first kept, count logged and stored in
    df.attrs['n_duplicates_dropped'].
    """
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp", kind="stable")
    dup = df["timestamp"].duplicated(keep="first")
    n_dup = int(dup.sum())
    if n_dup:
        log.warning("%s: dropped %d duplicate timestamps", csv_path, n_dup)
        df = df[~dup]
    out = df.set_index("timestamp")[["value"]]
    out.attrs["n_duplicates_dropped"] = n_dup
    return out


def load_windows(
    labels_json: str | Path, key: str
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return anomaly windows (start, end), UTC, for one series key."""
    with open(labels_json, encoding="utf-8") as f:
        data = json.load(f)
    if key not in data:
        raise KeyError(f"series '{key}' not found in {labels_json}")
    return [
        (pd.Timestamp(s, tz="UTC"), pd.Timestamp(e, tz="UTC")) for s, e in data[key]
    ]


def add_point_labels(
    df: pd.DataFrame, windows: list[tuple[pd.Timestamp, pd.Timestamp]]
) -> pd.DataFrame:
    """Add 'label' = 1 if timestamp inside any window (inclusive), else 0.

    For plots/EDA only. Evaluation uses the windows, never this column.
    """
    out = df.copy()
    out["label"] = 0
    for start, end in windows:
        out.loc[(out.index >= start) & (out.index <= end), "label"] = 1
    return out