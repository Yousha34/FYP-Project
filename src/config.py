SEED = 42

FEATURE_CFG = {
    "windows": {"1h": "1h", "1d": "1D"},  # time-based; steps = window / data step
    "lags": [1, 2, 3, 5],
    "min_frac": 0.5,  # rolling window needs >= min_frac * window past points
}


def feature_columns(cfg: dict = FEATURE_CFG) -> list[str]:
    """Single source of truth for feature names and order."""
    cols = ["value"]
    for name in cfg["windows"]:
        cols += [f"{s}_{name}" for s in ("mean", "std", "min", "max", "zscore")]
    cols += [f"lag_{k}" for k in cfg["lags"]]
    cols += ["diff_1", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend"]
    return cols