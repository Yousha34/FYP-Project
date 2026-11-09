import pandas as pd
import pytest

from src.datasets.labels import (
    merge_windows,
    parse_windows_csv,
    point_labels_to_windows,
    resolve_labels,
    windows_from_label_column,
)


def _ts(s):
    return pd.Timestamp(s, tz="UTC")


def _series(values, start="2014-01-01 00:00"):
    idx = pd.date_range(start, periods=len(values), freq="5min", tz="UTC")
    return pd.Series(values, index=idx)


def test_runs_become_windows():
    s = _series([0, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    w = point_labels_to_windows(s)
    assert w == [
        (s.index[1], s.index[2]),
        (s.index[5], s.index[5]),  # single row -> start == end
        (s.index[7], s.index[9]),  # run touching the end
    ]


def test_run_at_start_and_all_ones_and_all_zeros():
    s = _series([1, 1, 0])
    assert point_labels_to_windows(s) == [(s.index[0], s.index[1])]
    s1 = _series([1, 1, 1])
    assert point_labels_to_windows(s1) == [(s1.index[0], s1.index[2])]
    assert point_labels_to_windows(_series([0, 0, 0])) == []


def test_invalid_labels_rejected():
    with pytest.raises(ValueError):
        point_labels_to_windows(_series([0, 1, 2]))
    with pytest.raises(ValueError):
        point_labels_to_windows(_series([0, 1, float("nan")]))
    with pytest.raises(ValueError):
        point_labels_to_windows(_series(["0", "x", "1"]))


def test_naive_index_treated_as_utc():
    s = pd.Series([0, 1], index=pd.date_range("2014-01-01", periods=2, freq="5min"))
    (start, _), = point_labels_to_windows(s)
    assert str(start.tz) == "UTC"


def test_merge_windows_sorts_merges_and_validates():
    a = (_ts("2014-01-01 00:00"), _ts("2014-01-01 02:00"))
    b = (_ts("2014-01-01 01:00"), _ts("2014-01-01 03:00"))  # overlaps a
    c = (_ts("2014-01-01 03:00"), _ts("2014-01-01 04:00"))  # touches merged end
    d = (_ts("2014-01-02 00:00"), _ts("2014-01-02 01:00"))
    assert merge_windows([d, b, a, c]) == [(a[0], c[1]), d]
    with pytest.raises(ValueError):
        merge_windows([(_ts("2014-01-01 05:00"), _ts("2014-01-01 04:00"))])


def test_label_column_csv_sorted_and_dedup(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame({
        "timestamp": ["2014-01-01 00:10", "2014-01-01 00:00", "2014-01-01 00:05",
                      "2014-01-01 00:15", "2014-01-01 00:05"],
        "value": [3, 1, 2, 4, 99],
        "label": [0, 0, 1, 1, 0],  # duplicate 00:05 (label 0) must be dropped, first kept
    }).to_csv(p, index=False)
    # sorted: 00:00=0, 00:05=1 (first kept), 00:10=0, 00:15=1 -> two separate windows
    assert windows_from_label_column(p) == [
        (_ts("2014-01-01 00:05"), _ts("2014-01-01 00:05")),
        (_ts("2014-01-01 00:15"), _ts("2014-01-01 00:15")),
    ]

def test_label_column_missing_columns(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame({"timestamp": ["2014-01-01"], "value": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        windows_from_label_column(p)


def test_parse_windows_csv(tmp_path):
    p = tmp_path / "w.csv"
    pd.DataFrame({
        "start": ["2014-01-02 00:00", "2014-01-01 00:00"],
        "end": ["2014-01-02 01:00", "2014-01-01 02:00"],
    }).to_csv(p, index=False)
    assert parse_windows_csv(p) == [
        (_ts("2014-01-01 00:00"), _ts("2014-01-01 02:00")),
        (_ts("2014-01-02 00:00"), _ts("2014-01-02 01:00")),
    ]
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"start": ["2014-01-01"], "stop": ["2014-01-02"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        parse_windows_csv(bad)
    blank = tmp_path / "blank.csv"
    pd.DataFrame({"start": ["2014-01-01"], "end": [None]}).to_csv(blank, index=False)
    with pytest.raises(ValueError):
        parse_windows_csv(blank)


def test_resolve_labels_priority_and_unlabelled(tmp_path):
    plain = tmp_path / "plain.csv"
    pd.DataFrame({"timestamp": ["2014-01-01 00:00", "2014-01-01 00:05"],
                  "value": [1, 2]}).to_csv(plain, index=False)
    assert resolve_labels(plain) == ([], "none")  # unlabelled, NOT "no anomalies"

    labelled = tmp_path / "labelled.csv"
    pd.DataFrame({"timestamp": ["2014-01-01 00:00", "2014-01-01 00:05"],
                  "value": [1, 2], "label": [0, 0]}).to_csv(labelled, index=False)
    assert resolve_labels(labelled) == ([], "label_column")  # labelled, zero anomalies

    w = tmp_path / "w.csv"
    pd.DataFrame({"start": ["2014-01-01 00:00"], "end": ["2014-01-01 00:05"]}).to_csv(
        w, index=False)
    windows, source = resolve_labels(labelled, w)  # windows CSV wins over label column
    assert source == "windows_csv" and len(windows) == 1