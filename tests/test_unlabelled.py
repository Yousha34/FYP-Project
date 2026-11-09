import json

import numpy as np
import pandas as pd

from src.datasets.labels import labels_for_series
from src.evaluation.events import alert_summary
from src.pipeline import run_one

KEY = "syn/x.csv"
N = 2000  # 60/20/20 -> val rows 1200..1599
T0 = pd.Timestamp("2014-01-01", tz="UTC")
WIN = (1300, 1330)  # inside validation


def _make(root, labels="with"):
    """labels: 'with' (one window), 'empty' (key with []), 'missing_key' ({}), 'no_file'."""
    idx = pd.date_range(T0, periods=N, freq="5min")
    rng = np.random.default_rng(0)
    v = 10 + 2 * np.sin(2 * np.pi * np.arange(N) / 288) + rng.normal(0, 0.3, N)
    v[WIN[0] : WIN[1] + 1] += 8
    (root / "data" / "syn").mkdir(parents=True)
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False)
    if labels != "no_file":
        (root / "labels").mkdir()
        fmt = "%Y-%m-%d %H:%M:%S.000000"
        wj = {"with": [[idx[WIN[0]].strftime(fmt), idx[WIN[1]].strftime(fmt)]],
              "empty": [], "missing_key": None}[labels]
        data = {} if wj is None else {KEY: wj}
        (root / "labels" / "combined_windows.json").write_text(json.dumps(data))
    return root


def test_labels_for_series_cases(tmp_path):
    for mode, expected in (("with", True), ("empty", True), ("missing_key", False),
                           ("no_file", False)):
        root = _make(tmp_path / mode, mode)
        wins, labelled = labels_for_series(root / "labels" / "combined_windows.json", KEY)
        assert labelled is expected
        assert len(wins) == (1 if mode == "with" else 0)


def test_unlabelled_metrics_have_no_labelled_keys(tmp_path):
    for mode in ("missing_key", "no_file"):
        r = run_one(KEY, "zscore", root=_make(tmp_path / mode, mode))
        m = r["metrics"]
        assert r["labelled"] is False and r["windows"] == [] and m["labelled"] is False
        for banned in ("f1", "precision", "recall", "false_alarms_per_day", "n_windows"):
            assert banned not in m
        assert {"n_alerts", "alerts_per_day", "flagged_rate", "n_flagged"} <= set(m)
        assert 0 <= m["flagged_rate"] <= 1
        assert r["n_train_anomaly_dropped"] == 0


def test_labelled_with_zero_anomalies_is_not_unlabelled(tmp_path):
    r = run_one(KEY, "zscore", root=_make(tmp_path / "e", "empty"))
    m = r["metrics"]
    assert r["labelled"] is True and m["n_windows"] == 0
    assert np.isnan(m["recall"]) and np.isnan(m["f1"])
    assert m["n_false_alarms"] == m["n_alerts"]  # every alert is a false alarm


def test_labelled_result_unchanged_by_the_new_branch(tmp_path):
    r = run_one(KEY, "iforest", root=_make(tmp_path / "w", "with"))
    m = r["metrics"]
    assert r["labelled"] is True and len(r["windows"]) == 1
    assert m["n_windows"] == 1 and "f1" in m


def test_unlabelled_threshold_uses_all_val_rows(tmp_path):
    lab = run_one(KEY, "zscore", root=_make(tmp_path / "a", "with"))
    unl = run_one(KEY, "zscore", root=_make(tmp_path / "b", "missing_key"))
    # the 31 anomaly rows (~8% of val) are included -> the 99th percentile is higher
    assert unl["threshold"] > lab["threshold"]


def test_alert_summary_counts_and_period_filter():
    idx = pd.date_range("2014-01-01", periods=10, freq="1D", tz="UTC")
    scores = pd.Series([np.nan, 1, 5, 6, 1, 1, 7, 1, 1, 1], index=idx)
    alerts = [idx[2], idx[3], idx[6], idx[9]]  # idx[9] is outside the period below
    s = alert_summary(alerts, scores, 4.0, idx[0], idx[8])
    assert s["n_alerts"] == 3 and s["n_scored"] == 9 and s["n_flagged"] == 3
    assert s["flagged_rate"] == 3 / 9 and s["days"] == 8
    assert s["alerts_per_day"] == 3 / 8
    assert "f1" not in s and "precision" not in s