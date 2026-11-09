import numpy as np
import pandas as pd

from src.config import feature_columns
from src.features.build import build_features

CFG = {"windows": {"s": 4, "m": 10}, "lags": [1, 2, 3, 5], "min_frac": 0.5}


def _df(n=900, start="2014-01-03"):  # 2014-01-03 is a Friday
    idx = pd.date_range(start, periods=n, freq="5min", tz="UTC", name="timestamp")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"value": rng.normal(10, 1, n)}, index=idx)


def test_columns_nan_and_warmup_count():
    df = _df()
    f = build_features(df, CFG)
    assert list(f.columns) == feature_columns(CFG)
    assert not f.isna().any().any()
    assert f.attrs["n_dropped"] == 5 and len(f) == len(df) - 5  # lag_5 / window m need 5 rows


def test_no_future_leakage():
    df = _df()
    t = 500
    ts = df.index[t]
    a = build_features(df, CFG)
    df2 = df.copy()
    df2.iloc[t, 0] += 1000
    b = build_features(df2, CFG)
    before = a.index[a.index < ts]
    pd.testing.assert_frame_equal(a.loc[before], b.loc[before])  # past unchanged
    assert a.loc[ts, "value"] != b.loc[ts, "value"]  # the changed row itself changes
    assert a.loc[ts, "mean_m"] == b.loc[ts, "mean_m"]  # not in its own baseline
    assert a.loc[ts, "std_m"] == b.loc[ts, "std_m"]


def test_rolling_matches_manual_past_window():
    df = _df()
    f = build_features(df, CFG)
    t = 100
    past = df["value"].iloc[t - 10 : t]
    ts = df.index[t]
    assert abs(f.loc[ts, "mean_m"] - past.mean()) < 1e-9
    assert abs(f.loc[ts, "max_m"] - past.max()) < 1e-12
    assert f.loc[ts, "lag_3"] == df["value"].iloc[t - 3]
    assert abs(f.loc[ts, "diff_1"] - (df["value"].iloc[t] - df["value"].iloc[t - 1])) < 1e-12


def test_gap_row_is_dropped():
    df = _df()
    df.iloc[300, 0] = np.nan
    f = build_features(df, CFG)
    assert df.index[300] not in f.index


def test_time_features():
    f = build_features(_df(), CFG)
    fri_noon = pd.Timestamp("2014-01-03 12:00", tz="UTC")
    sat_noon = pd.Timestamp("2014-01-04 12:00", tz="UTC")
    assert f.loc[fri_noon, "is_weekend"] == 0 and f.loc[sat_noon, "is_weekend"] == 1
    assert abs(f.loc[pd.Timestamp("2014-01-03 06:00", tz="UTC"), "hour_sin"] - 1) < 1e-9
    assert abs(f.loc[pd.Timestamp("2014-01-04 00:00", tz="UTC"), "hour_cos"] - 1) < 1e-9
    assert f[["hour_sin", "hour_cos", "dow_sin", "dow_cos"]].abs().max().max() <= 1 + 1e-9


def test_default_config_runs():
    f = build_features(_df(1000))
    assert list(f.columns) == feature_columns()
    assert f.attrs["n_dropped"] >= 144  # 1-day window needs 144 past points (min_frac 0.5)
    assert f.attrs["skipped_windows"] == []


def test_coarse_step_skips_windows_shorter_than_two_samples():
    hourly = pd.DataFrame(
        {"value": np.linspace(1, 2, 200)},
        index=pd.date_range("2014-01-03", periods=200, freq="1h", tz="UTC"),
    )
    f = build_features(hourly)
    assert f.attrs["skipped_windows"] == ["1h"]
    assert "mean_1h" not in f.columns and "mean_1d" in f.columns
    assert len(f) > 0 and not f.isna().any().any()

    daily = pd.DataFrame(
        {"value": np.linspace(1, 2, 40)},
        index=pd.date_range("2014-01-03", periods=40, freq="1D", tz="UTC"),
    )
    g = build_features(daily)
    assert g.attrs["skipped_windows"] == ["1h", "1d"]
    assert "mean_1h" not in g.columns and "mean_1d" not in g.columns
    assert "value" in g.columns and "lag_5" in g.columns and len(g) > 0