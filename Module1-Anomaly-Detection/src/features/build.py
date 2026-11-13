from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import FEATURE_CFG, feature_columns
from src.timeutil import infer_step, to_steps

log = logging.getLogger(__name__)
EPS = 1e-8


def usable_window_steps(window: int | str | pd.Timedelta, step: pd.Timedelta) -> int | None:
    """Steps for a rolling window, or None when fewer than 2 samples exist.

    A 1-hour window on hourly data is one sample. Rolling std needs two, and pandas
    rejects min_periods > window. That window is skipped; coarser windows stay.
    """
    if isinstance(window, (int, np.integer)):
        w = int(window)
    else:
        td = pd.Timedelta(window)
        if td < step:
            return None
        w = to_steps(window, step)
    return w if w >= 2 else None


def build_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """All features use the current and PAST values only (no future leakage).

    - 'value' is the current reading; rolling stats use past values only (shift(1)),
      so the current value is never part of its own baseline.
    - A window that covers fewer than 2 samples at this series' step is omitted
      (logged, and listed in attrs['skipped_windows']). On 5-minute data nothing is
      skipped. On hourly data the 1h block is skipped and the 1d block (24 steps) stays.
    - Rows with any NaN (warm-up, gaps, short-gap leftovers) are dropped and counted in
      out.attrs['n_dropped'] (also logged). Caller must align scores back by index.
    """
    cfg = cfg or FEATURE_CFG
    v = df["value"].astype(float)
    past = v.shift(1)
    out: dict[str, pd.Series | np.ndarray] = {"value": v}

    step = infer_step(df.index)
    windows: dict[str, int] = {}
    skipped: list[str] = []
    for name, spec in cfg["windows"].items():
        w = usable_window_steps(spec, step)
        if w is None:
            skipped.append(name)
            log.info("build_features: skipping window %s (fewer than 2 samples at step %s)",
                     name, step)
            continue
        windows[name] = w
        r = past.rolling(w, min_periods=max(2, int(w * cfg["min_frac"])))
        mean, std = r.mean(), r.std()
        out[f"mean_{name}"] = mean
        out[f"std_{name}"] = std
        out[f"min_{name}"] = r.min()
        out[f"max_{name}"] = r.max()
        out[f"zscore_{name}"] = (v - mean) / std.clip(lower=EPS)

    for k in cfg["lags"]:
        out[f"lag_{k}"] = v.shift(k)
    out["diff_1"] = v - v.shift(1)

    idx = df.index
    hour = (idx.hour + idx.minute / 60).to_numpy()
    dow = (idx.day_of_week + hour / 24).to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["is_weekend"] = (idx.day_of_week  >= 5).astype(float)

    feats = pd.DataFrame(out, index=idx)[feature_columns({**cfg, "windows": windows})]
    n_before = len(feats)
    feats = feats.dropna()
    n_dropped = n_before - len(feats)
    log.info("build_features: dropped %d of %d rows (warm-up/gaps)", n_dropped, n_before)
    feats.attrs["n_dropped"] = n_dropped
    feats.attrs["skipped_windows"] = skipped
    return feats