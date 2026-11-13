import numpy as np
import pytest

from src.scoring.threshold import calibrate_threshold


def test_only_normal_rows_used():
    s = np.array([1.0, 2.0, 3.0, 4.0, 1000.0])
    m = np.array([True, True, True, True, False])
    assert calibrate_threshold(s, m, 100) == 4.0  # anomaly row 1000 ignored
    s2 = s.copy()
    s2[4] = 5000.0
    assert calibrate_threshold(s2, m, 99) == calibrate_threshold(s, m, 99)


def test_nan_ignored_and_percentile():
    s = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0])
    m = np.ones(6, dtype=bool)
    assert calibrate_threshold(s, m, 50) == 3.0


def test_errors():
    with pytest.raises(ValueError):
        calibrate_threshold(np.ones(3), np.ones(2, dtype=bool))
    with pytest.raises(ValueError):
        calibrate_threshold(np.array([np.nan]), np.array([True]))