import numpy as np
import pandas as pd

from src.dashboard.plots import parts_table, series_figure
from src.evaluation.summary import data_summary


def _df(n=1000, gap_rows=()):
    idx = pd.date_range("2014-01-01", periods=n, freq="5min", tz="UTC")
    df = pd.DataFrame({"value": np.arange(n, dtype=float), "interpolated": False,
                       "gap": False}, index=idx)
    for g in gap_rows:
        df.iloc[g, df.columns.get_loc("gap")] = True
    return df


def test_parts_table_labelled():
    df = _df()
    windows = [(df.index[700], df.index[710]), (df.index[590], df.index[610])]
    s = data_summary(df, windows, labelled=True)
    t = parts_table(s)
    assert list(t.columns) == ["part", "from", "to", "rows", "windows", "crossing_edge"]
    assert t["part"].tolist() == ["train", "val", "test"]
    assert t["rows"].tolist() == [600, 200, 200]
    assert t["windows"].tolist() == [0, 1, 0]
    assert t["crossing_edge"].tolist() == [1, 1, 0]


def test_parts_table_unlabelled_has_no_window_counts():
    s = data_summary(_df(), [], labelled=False)
    t = parts_table(s)
    assert t["windows"].isna().all() and t["crossing_edge"].isna().all()


def test_series_figure_shapes_and_traces():
    df = _df()
    windows = [(df.index[700], df.index[710]), (df.index[800], df.index[820])]
    fig = series_figure(df, windows, data_summary(df, windows, labelled=True))
    assert len(fig.layout.shapes) == 3 + 2  # 3 parts + 2 real windows
    assert len(fig.data) == 1 and len(fig.data[0].y) == 1000


def test_series_figure_unlabelled_and_gaps():
    df = _df(gap_rows=(5, 6))
    fig = series_figure(df, [], data_summary(df, [], labelled=False))
    assert len(fig.layout.shapes) == 3  # parts only, no windows drawn
    assert len(fig.data) == 2  # value + gap markers
    assert len(fig.data[1].x) == 2