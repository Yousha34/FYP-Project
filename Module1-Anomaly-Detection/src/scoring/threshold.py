from __future__ import annotations

import numpy as np


def calibrate_threshold(val_scores: np.ndarray, normal_mask: np.ndarray, pct: float = 99.0) -> float:
    """Percentile of scores on NORMAL validation rows only.
    NaN scores (warm-up, gaps) are ignored. Anomaly-window rows never influence the threshold."""
    s = np.asarray(val_scores, dtype=float)
    m = np.asarray(normal_mask, dtype=bool)
    if len(s) != len(m):
        raise ValueError("val_scores and normal_mask must have the same length")
    vals = s[m & np.isfinite(s)]
    if len(vals) == 0:
        raise ValueError("no finite normal scores to calibrate on")
    return float(np.percentile(vals, pct))