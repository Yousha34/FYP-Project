from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.models.base import BaseDetector
from src.timeutil import infer_step, to_steps

log = logging.getLogger(__name__)
EPS = 1e-8


class ZScoreDetector(BaseDetector):
    """score = |value - rolling_mean| / rolling_std, stats from PAST values only (shift(1)).

    - window: int (steps) or time ('1D', '6h', Timedelta). Time windows are converted to steps
      from the data interval at score time (needs a DataFrame with a DatetimeIndex).
      Default '1D' = 288 steps on 5-minute data (same as before).
    - min_periods: minimum past points needed (default window // 2, at least 2); rows with
      less history, and rows whose value is NaN (gaps), get NaN score (not normal, not anomaly).
    - If a time window covers fewer than 2 samples (a 1-day window on daily data), the
      window is widened to 2 samples and a warning is logged. One sample cannot make a std,
      and a hard error here would stop tuning for every model.
    - rolling_std == 0 is clipped to EPS: same value -> score 0, any change -> very large score.
    - Stateless: fit() learns nothing. Score the FULL regularized series, then slice by split;
      val/test rows then use past data (incl. train) only, which is leak-free.
    """

    name = "zscore"

    def __init__(self, window: int | str | pd.Timedelta = "1D", min_periods: int | None = None):
        self.window = window
        self.min_periods = min_periods
        if isinstance(window, (int, np.integer)):
            self._check(int(window), min_periods)

    @staticmethod
    def _check(w: int, mp: int | None) -> int:
        mp = max(2, w // 2) if mp is None else mp
        if mp < 2 or mp > w:
            raise ValueError("need 2 <= min_periods <= window")
        return mp

    def _resolve(self, X) -> tuple[int, int]:
        if isinstance(self.window, (int, np.integer)):
            w = int(self.window)
        else:
            if not isinstance(X, pd.DataFrame):
                raise TypeError("time-based window needs a DataFrame with a DatetimeIndex")
            step = infer_step(X.index)
            td = pd.Timedelta(self.window)
            w = 1 if td < step else to_steps(self.window, step)
            if w < 2:
                log.warning("z-score window %s is %s sample(s) at step %s; using 2 samples",
                            self.window, w, step)
                w = 2
        return w, self._check(w, self.min_periods)

    def fit(self, X_train=None) -> ZScoreDetector:
        return self

    def score(self, X) -> np.ndarray:
        w, mp = self._resolve(X)
        s = X["value"] if isinstance(X, pd.DataFrame) else pd.Series(X)
        roll = s.shift(1).rolling(w, min_periods=mp)
        z = (s - roll.mean()).abs() / roll.std().clip(lower=EPS)
        return z.to_numpy(dtype=float)