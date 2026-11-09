import json

import numpy as np
import pandas as pd
import pytest

from src.datasets.registry import list_datasets, list_nab_series, list_uploads
from src.datasets.upload import save_upload, validate_upload


def _csv(path, n=1200, label=False, freq="5min"):
    idx = pd.date_range("2014-01-01", periods=n, freq=freq, tz="UTC")
    df = pd.DataFrame({"timestamp": idx, "value": np.random.default_rng(0).normal(10, 1, n)})
    if label:
        df["label"] = 0
        df.loc[500:520, "label"] = 1
    df.to_csv(path, index=False)
    return path


def test_valid_unlabelled(tmp_path):
    r = validate_upload(_csv(tmp_path / "a.csv"))
    assert r["ok"] and r["info"]["labels_source"] == "none" and r["info"]["step_seconds"] == 300


def test_valid_label_column(tmp_path):
    r = validate_upload(_csv(tmp_path / "a.csv", label=True))
    assert r["ok"] and r["info"]["labels_source"] == "label_column" and r["info"]["n_windows"] == 1


def test_errors_are_reported_not_raised(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"time": ["2014-01-01"], "v": [1]}).to_csv(p, index=False)
    r = validate_upload(p)
    assert not r["ok"] and "missing required column" in r["errors"][0]

    short = _csv(tmp_path / "short.csv", n=50)
    assert not validate_upload(short)["ok"]
    assert validate_upload(short, min_rows=10)["ok"]

    big = _csv(tmp_path / "big.csv")
    r = validate_upload(big, max_bytes=100)
    assert not r["ok"] and "MB" in r["errors"][0]

    junk = tmp_path / "junk.csv"
    junk.write_text("timestamp,value\nnot-a-date,1\n" * 2000)
    assert not validate_upload(junk)["ok"]


def test_blank_values_warn_or_error(tmp_path):
    p = _csv(tmp_path / "a.csv")
    df = pd.read_csv(p)
    df.loc[:10, "value"] = None
    df.to_csv(p, index=False)
    r = validate_upload(p)
    assert r["ok"] and any("blank" in w for w in r["warnings"])
    df.loc[:400, "value"] = None
    df.to_csv(p, index=False)
    assert not validate_upload(p)["ok"]


def test_duplicates_warn_and_dedup(tmp_path):
    p = _csv(tmp_path / "a.csv")
    df = pd.read_csv(p)
    pd.concat([df, df.iloc[[5]]]).to_csv(p, index=False)
    r = validate_upload(p)
    assert r["ok"] and r["info"]["n_duplicates_dropped"] == 1 and r["info"]["rows"] == 1200


def test_bad_label_values_become_error(tmp_path):
    p = _csv(tmp_path / "a.csv", label=True)
    df = pd.read_csv(p)
    df.loc[3, "label"] = 7
    df.to_csv(p, index=False)
    r = validate_upload(p)
    assert not r["ok"] and "labels problem" in r["errors"][0]


def test_save_upload_layout_matches_pipeline(tmp_path):
    from src.loaders.nab_loader import load_series, load_windows

    base = tmp_path / "uploads"
    root = save_upload("mine", _csv(tmp_path / "a.csv", label=True), base=base)
    key = "mine/series.csv"
    df = load_series(root / "data" / key)
    wins = load_windows(root / "labels" / "combined_windows.json", key)
    assert len(df) == 1200 and len(wins) == 1
    assert wins[0][0] == df.index[500] and wins[0][1] == df.index[520]
    meta = json.loads((root / "meta.json").read_text())
    assert meta["labels_source"] == "label_column" and meta["key"] == key


def test_save_unlabelled_has_no_key_in_json(tmp_path):
    base = tmp_path / "uploads"
    root = save_upload("plain", _csv(tmp_path / "a.csv"), base=base)
    labels = json.loads((root / "labels" / "combined_windows.json").read_text())
    assert labels == {}  # unlabelled is NOT "zero anomalies"
    assert json.loads((root / "meta.json").read_text())["labels_source"] == "none"


def test_save_upload_name_and_overwrite_rules(tmp_path):
    base = tmp_path / "uploads"
    src = _csv(tmp_path / "a.csv")
    for bad in ("", "a b", "../x", "x" * 41):
        with pytest.raises(ValueError):
            save_upload(bad, src, base=base)
    save_upload("ok", src, base=base)
    with pytest.raises(FileExistsError):
        save_upload("ok", src, base=base)
    save_upload("ok", src, base=base, overwrite=True)
    with pytest.raises(ValueError):
        save_upload("bad", tmp_path / "missing_cols.csv" if False else _short(tmp_path), base=base)


def _short(tmp_path):
    return _csv(tmp_path / "s.csv", n=10)


def test_registry_lists(tmp_path):
    nab = tmp_path / "NAB"
    (nab / "data" / "catA").mkdir(parents=True)
    (nab / "data" / "catB").mkdir(parents=True)
    (nab / "data" / "catA" / "x.csv").write_text("timestamp,value\n")
    (nab / "data" / "catB" / "y.csv").write_text("timestamp,value\n")
    (nab / "labels").mkdir()
    (nab / "labels" / "combined_windows.json").write_text(
        json.dumps({"catA/x.csv": [["2014-01-01 00:00:00.000000", "2014-01-01 01:00:00.000000"]],
                    "catB/y.csv": []}))
    df = list_nab_series(nab)
    assert df["key"].tolist() == ["catA/x.csv", "catB/y.csv"]
    assert df["n_windows"].tolist() == [1, 0]
    assert list_nab_series(nab, min_windows=1)["key"].tolist() == ["catA/x.csv"]
    assert list_nab_series(tmp_path / "nope").empty

    base = tmp_path / "uploads"
    save_upload("mine", _csv(tmp_path / "a.csv"), base=base)
    assert [m["name"] for m in list_uploads(base)] == ["mine"]
    ids = [d["dataset_id"] for d in list_datasets(nab, base)]
    assert ids == ["nab", "mine"]
    assert list_datasets(tmp_path / "nope", tmp_path / "nope2") == []