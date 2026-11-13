from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

Window = tuple[pd.Timestamp, pd.Timestamp]


def time_split(
    df: pd.DataFrame, train: float = 0.6, val: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split by row position. No shuffling. test = remaining fraction."""
    if not (train > 0 and val > 0 and train + val < 1):
        raise ValueError("need train > 0, val > 0 and train + val < 1")
    if not df.index.is_monotonic_increasing:
        raise ValueError("df index must be sorted by time")
    n = len(df)
    i1 = int(n * train)
    i2 = int(n * (train + val))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


def normal_mask(df: pd.DataFrame, windows: list[Window]) -> pd.Series:
    """True for rows outside every anomaly window (window ends inclusive)."""
    mask = pd.Series(True, index=df.index)
    for start, end in windows:
        mask &= ~((df.index >= start) & (df.index <= end))
    return mask


def drop_anomaly_rows(df: pd.DataFrame, windows: list[Window]) -> pd.DataFrame:
    """Design decision 2: remove window rows from TRAIN so the model learns 'normal' only."""
    out = df[normal_mask(df, windows)]
    log.info("dropped %d anomaly-window rows from train", len(df) - len(out))
    return out


def split_windows(
    windows: list[Window], part: pd.DataFrame
) -> tuple[list[Window], list[Window]]:
    """(inside, boundary). inside = windows fully inside `part` (used for evaluation).
    boundary = windows that overlap `part` but cross its edge (excluded, logged).
    Empty part -> ([], [])."""
    if part.empty:
        return [], []
    start, end = part.index[0], part.index[-1]
    inside = [(s, e) for s, e in windows if s >= start and e <= end]
    boundary = [(s, e) for s, e in windows
                if s <= end and e >= start and not (s >= start and e <= end)]
    if boundary:
        log.warning("%d window(s) cross a split boundary and are excluded", len(boundary))
    return inside, boundary


def windows_in_part(
    windows: list[Window], part: pd.DataFrame
) -> tuple[list[Window], int]:
    """Design decision 4: windows fully inside `part` are used for evaluation.
    Windows that overlap `part` but cross its edge are excluded and counted (and logged)."""
    inside, boundary = split_windows(windows, part)
    return inside, len(boundary)