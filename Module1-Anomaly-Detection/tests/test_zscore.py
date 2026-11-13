import numpy as np
import pandas as pd
import pytest

from src.models.base import BaseDetector
from src.models.zscore import ZScoreDetector


def _df(values):
    idx = pd.date_range("2014-01-01", periods=len(values), freq="5min", tz="UTC")
    return pd.DataFrame({"value": values}, index=idx)


def test_interface():
    d = ZScoreDetector(window=4)
    assert isinstance(d, BaseDetector) and d.name == "zscore"
    assert d.fit(_df([1.0] * 10)) is d


def test_length_and_warmup_nan():
    sc = ZScoreDetector(window=4).score(_df(np.arange(30, dtype=float)))
    assert len(sc) == 30 and np.isnan(sc[0]) and np.isfinite(sc[4:]).all()


def test_current_value_not_in_own_baseline():
    sc = ZScoreDetector(window=4, min_periods=4).score(_df([1.0, 2.0, 3.0, 4.0, 10.0]))
    past = np.array([1.0, 2.0, 3.0, 4.0])
    assert sc[4] == pytest.approx(abs(10.0 - past.mean()) / past.std(ddof=1))


def test_future_change_does_not_change_past_scores():
    v = np.sin(np.arange(60) / 3.0)
    a = ZScoreDetector(window=8).score(_df(v))
    v2 = v.copy()
    v2[-1] = 1e6
    b = ZScoreDetector(window=8).score(_df(v2))
    np.testing.assert_allclose(a[:-1], b[:-1], equal_nan=True)
    assert b[-1] > a[-1]


def test_constant_series_no_crash():
    sc = ZScoreDetector(window=4).score(_df([5.0] * 20))
    assert np.isfinite(sc[4:]).all() and (sc[4:] == 0).all()
    jump = ZScoreDetector(window=4).score(_df([5.0] * 10 + [6.0]))
    assert np.isfinite(jump[-1]) and jump[-1] > 1e3


def test_gap_value_gives_nan_score():
    v = np.arange(30, dtype=float)
    v[15] = np.nan
    sc = ZScoreDetector(window=4).score(_df(v))
    assert np.isnan(sc[15])


def test_bad_min_periods():
    with pytest.raises(ValueError):
        ZScoreDetector(window=4, min_periods=1)