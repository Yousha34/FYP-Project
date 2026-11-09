from __future__ import annotations

import numpy as np
import pandas as pd


def infer_step(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Median spacing of a time index (robust to a few gaps)."""
    if len(index) < 2:
        raise ValueError("need at least 2 timestamps to infer the step")
    step = pd.Series(index).diff().median()
    if pd.isna(step) or step <= pd.Timedelta(0):
        raise ValueError("could not infer a positive step from the index")
    return step


def to_steps(window: int | str | pd.Timedelta, step: pd.Timedelta) -> int:
    """int -> used as steps unchanged. '1h' / '1D' / Timedelta -> number of steps (>= 1)."""
    if isinstance(window, (int, np.integer)):
        return int(window)
    td = pd.Timedelta(window)
    if td < step:
        raise ValueError(f"window {td} is shorter than the data step {step}")
    return max(1, round(td / step))