import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features
from src.models.zscore import ZScoreDetector
from src.timeutil import infer_step, to_steps


def _df(n=800, freq="5min"):
    idx = pd.date_range("2014-01-03", periods=n, freq=freq, tz="UTC", name="timestamp")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"value": rng.normal(10, 1, n)}, index=idx)


def test_infer_step_and_gap_robust():
    for f in ("1min", "5min", "1h"):
        assert infer_step(_df(50, f).index) == pd.Timedelta(f)
    d = _df(50)
    d = d.drop(d.index[20:23])  # a gap must not change the median step
    assert infer_step(d.index) == pd.Timedelta("5min")


def test_to_steps():
    five = pd.Timedelta("5min")
    assert to_steps(7, five) == 7
    assert to_steps("1h", five) == 12
    assert to_steps("1D", five) == 288
    assert to_steps("1h", pd.Timedelta("1min")) == 60
    with pytest.raises(ValueError):
        to_steps("1min", five)


def test_features_time_window_equals_int_window_on_5min():
    df = _df()
    a = build_features(df, {"windows": {"s": "20min"}, "lags": [1], "min_frac": 0.5})
    b = build_features(df, {"windows": {"s": 4}, "lags": [1], "min_frac": 0.5})
    pd.testing.assert_frame_equal(a, b)


def test_features_time_window_scales_with_interval():
    df = _df(300, "1min")
    cfg = {"windows": {"s": "20min"}, "lags": [1], "min_frac": 0.5}
    f = build_features(df, cfg)
    t = 100
    past = df["value"].iloc[t - 20 : t]
    assert abs(f.loc[df.index[t], "mean_s"] - past.mean()) < 1e-9


def test_zscore_time_window_equals_int_window():
    df = _df(700)
    np.testing.assert_allclose(
        ZScoreDetector(window="20min").score(df), ZScoreDetector(window=4).score(df),
        equal_nan=True)
    np.testing.assert_allclose(
        ZScoreDetector().score(df), ZScoreDetector(window=288).score(df), equal_nan=True)
    d1 = _df(300, "1min")
    np.testing.assert_allclose(
        ZScoreDetector(window="20min").score(d1), ZScoreDetector(window=20).score(d1),
        equal_nan=True)


def test_zscore_time_window_needs_dataframe():
    with pytest.raises(TypeError):
        ZScoreDetector(window="1D").score(np.arange(10.0))


def test_zscore_coarse_step_uses_two_samples():
    daily = _df(40, "1D")
    sc = ZScoreDetector(window="1D").score(daily)
    assert len(sc) == 40 and np.isnan(sc[0]) and np.isfinite(sc[2:]).all()