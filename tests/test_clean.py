import numpy as np
import pandas as pd

from src.preprocessing.clean import gap_report, regularize

T0 = pd.Timestamp("2014-01-01", tz="UTC")


def _df(minutes, values):
    idx = pd.DatetimeIndex([T0 + pd.Timedelta(minutes=m) for m in minutes], name="timestamp")
    return pd.DataFrame({"value": values}, index=idx)


def test_regular_grid_and_step_from_median():
    df = _df([0, 5, 10, 15, 20], [1, 2, 3, 4, 5])
    out = regularize(df)
    assert out.attrs["step"] == pd.Timedelta(minutes=5)
    assert (out.index.to_series().diff().dropna() == pd.Timedelta(minutes=5)).all()
    assert not out["interpolated"].any() and not out["gap"].any()
    assert out["value"].tolist() == [1, 2, 3, 4, 5]


def test_small_gap_interpolated():
    df = _df([0, 5, 20, 25], [1, 2, 5, 6])  # 10 and 15 missing
    out = regularize(df, step=pd.Timedelta(minutes=5))
    assert len(out) == 6
    assert out["value"].tolist() == [1, 2, 3, 4, 5, 6]
    assert out["interpolated"].tolist() == [False, False, True, True, False, False]
    assert not out["gap"].any()


def test_large_gap_stays_nan_and_flagged():
    df = _df([0, 5, 10, 15, 50], [1, 2, 3, 4, 9])  # 20..45 missing = 6 steps
    out = regularize(df, max_gap_steps=3)
    assert out["gap"].sum() == 6 and out["value"].isna().sum() == 6
    assert not out["interpolated"].any()
    assert not out.loc[out["gap"], "value"].notna().any()


def test_gap_exactly_at_limit_is_interpolated():
    df = _df([0, 20], [0, 4])  # 3 missing steps
    out = regularize(df, step=pd.Timedelta(minutes=5), max_gap_steps=3)
    assert out["interpolated"].sum() == 3 and not out["gap"].any()


def test_original_nan_at_edge_is_gap():
    df = _df([0, 5, 10], [np.nan, 2, 3])
    out = regularize(df, step=pd.Timedelta(minutes=5))
    assert out["gap"].tolist() == [True, False, False]


def test_input_not_mutated_and_offgrid_counted():
    df = _df([0, 5, 11, 15], [1, 2, 3, 4])  # 11 is off the 5-min grid
    before = df.copy()
    out = regularize(df, step=pd.Timedelta(minutes=5))
    pd.testing.assert_frame_equal(df, before)
    assert out.attrs["n_offgrid_dropped"] == 1


def test_gap_report():
    df = _df([0, 5, 10, 15, 50], [1, 2, 3, 4, 9])
    rep = gap_report(regularize(df, max_gap_steps=3))
    assert rep["n_gap"] == 6 and rep["n_gap_segments"] == 1 and rep["longest_gap_steps"] == 6
    assert rep["n_interpolated"] == 0