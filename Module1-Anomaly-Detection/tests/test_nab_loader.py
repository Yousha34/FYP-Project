import json

import pandas as pd
import pytest

from src.loaders.nab_loader import add_point_labels, load_series, load_windows, series_key


def _write_csv(path, rows):
    pd.DataFrame(rows, columns=["timestamp", "value"]).to_csv(path, index=False)


def test_load_series_sorted_and_dedup(tmp_path):
    p = tmp_path / "s.csv"
    _write_csv(p, [
        ("2014-01-01 00:10:00", 3.0),
        ("2014-01-01 00:00:00", 1.0),
        ("2014-01-01 00:05:00", 2.0),
        ("2014-01-01 00:05:00", 99.0),  # duplicate, must be dropped
    ])
    df = load_series(p)
    assert df.index.is_monotonic_increasing
    assert len(df) == 3
    assert df.loc["2014-01-01 00:05:00", "value"] == 2.0  # first kept
    assert df.attrs["n_duplicates_dropped"] == 1
    assert str(df.index.tz) == "UTC"


def test_load_windows_and_missing_key(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps({
        "a/x.csv": [["2014-01-01 00:05:00.000000", "2014-01-01 00:10:00.000000"]]
    }))
    w = load_windows(p, "a/x.csv")
    assert w == [(pd.Timestamp("2014-01-01 00:05", tz="UTC"),
                  pd.Timestamp("2014-01-01 00:10", tz="UTC"))]
    with pytest.raises(KeyError):
        load_windows(p, "a/missing.csv")


def test_add_point_labels_inside_outside_inclusive(tmp_path):
    p = tmp_path / "s.csv"
    _write_csv(p, [(f"2014-01-01 00:{m:02d}:00", float(m)) for m in (0, 5, 10, 15, 20)])
    df = load_series(p)
    w = [(pd.Timestamp("2014-01-01 00:05", tz="UTC"),
          pd.Timestamp("2014-01-01 00:15", tz="UTC"))]
    out = add_point_labels(df, w)
    assert out["label"].tolist() == [0, 1, 1, 1, 0]  # boundaries inclusive
    assert "label" not in df.columns  # input not mutated


def test_series_key():
    assert series_key("data/raw/NAB/data/realAWSCloudwatch/x.csv") == "realAWSCloudwatch/x.csv"