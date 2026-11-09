import json

import numpy as np
import pandas as pd
import pytest

from src.pipeline import run_one

KEY = "syn/x.csv"
N = 2000  # 60/20/20 -> train 0..1199, val 1200..1599, test 1600..1999
T0 = pd.Timestamp("2014-01-01", tz="UTC")
WINS = [(400, 430), (1300, 1330), (1700, 1730)]  # train, val, test


def _make(root, test_offset=0.0):
    idx = pd.date_range(T0, periods=N, freq="5min")
    rng = np.random.default_rng(0)
    v = 10 + 2 * np.sin(2 * np.pi * np.arange(N) / 288) + rng.normal(0, 0.3, N)
    for s, e in WINS:
        v[s : e + 1] += 8
    v[1600:] += test_offset
    (root / "data" / "syn").mkdir(parents=True)
    (root / "labels").mkdir()
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False
    )
    wj = [[idx[s].strftime("%Y-%m-%d %H:%M:%S.000000"), idx[e].strftime("%Y-%m-%d %H:%M:%S.000000")]
          for s, e in WINS]
    (root / "labels" / "combined_windows.json").write_text(json.dumps({KEY: wj}))
    return root


@pytest.fixture
def root(tmp_path):
    return _make(tmp_path / "a")


@pytest.mark.parametrize("model", ["zscore", "iforest"])
def test_val_window_detected(root, model):
    r = run_one(KEY, model, root=root)
    m = r["metrics"]
    assert r["part"] == "val" and m["n_windows"] == 1 and m["recall"] == 1.0
    assert np.isfinite(r["threshold"]) and r["n_boundary"] == 0
    assert list(r["alerts"].columns) == ["time", "score", "severity"]


@pytest.mark.parametrize("model", ["lof", "ocsvm"])
def test_other_models_run(root, model):
    r = run_one(KEY, model, root=root)
    assert r["metrics"]["n_windows"] == 1 and np.isfinite(r["threshold"])
    assert len(r["scores"]) == 400


def test_train_anomaly_rows_removed(root):
    r = run_one(KEY, "iforest", root=root)
    assert r["n_train_anomaly_dropped"] == 31  # rows 400..430 inclusive


def test_test_set_guard(root):
    with pytest.raises(PermissionError):
        run_one(KEY, "zscore", root=root, eval_on="test")
    r = run_one(KEY, "zscore", root=root, eval_on="test", final=True)
    assert r["part"] == "test" and r["metrics"]["n_windows"] == 1


def test_unknown_model_and_bad_part(root):
    with pytest.raises(KeyError):
        run_one(KEY, "nope", root=root)
    with pytest.raises(ValueError):
        run_one(KEY, "zscore", root=root, eval_on="train")


@pytest.mark.parametrize("model", ["zscore", "iforest"])
def test_val_result_independent_of_test_data(tmp_path, model):
    a = run_one(KEY, model, root=_make(tmp_path / "a"))
    b = run_one(KEY, model, root=_make(tmp_path / "b", test_offset=50.0))
    assert a["threshold"] == b["threshold"]
    assert a["alerts"]["time"].tolist() == b["alerts"]["time"].tolist()
    assert a["metrics"]["f1"] == b["metrics"]["f1"]