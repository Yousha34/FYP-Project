import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.events import evaluate_events
from src.predictions.evaluation import NAB_LABELS, evaluate_from_nab, evaluate_prediction
from src.predictions.store import PredictionStore, StoreError
from src.predictions.types import ACCURACY_KEYS, PredictionRecord, new_id, now_iso

ALL = pd.date_range("2014-01-01", periods=6000, freq="5min", tz="UTC")
IDX = ALL[:1000]  # the scored period
ALERT_ROWS = [105, 200, 997]
KEY = "syn/x.csv"


def _w(a, b):
    return (ALL[a], ALL[b])


W1, W2, W3, W4 = _w(100, 110), _w(300, 310), _w(995, 1010), _w(5000, 5010)
# W1 caught by the alert at 105; W2 missed; W3 crosses the period end (excluded, and so is the
# alert at 997 inside it); W4 is outside the period. The alert at 200 is a false alarm.


def _make(tmp_path, complete=True):
    store = PredictionStore(tmp_path / "p")
    rec = PredictionRecord(
        prediction_id=new_id("pred"), dataset_id="nab", series_key=KEY,
        input_sha256="a" * 64, strategy_id="adapt_zscore", strategy_version=1,
        strategy_hash="h" * 64, execution_policy="adapt", created_at=now_iso())
    store.create_prediction(rec)
    if complete:
        scores = pd.DataFrame({"time": IDX, "score": np.full(len(IDX), 0.5), "threshold": 1.0,
                               "flagged": False})
        alerts = pd.DataFrame({"time": [IDX[r] for r in ALERT_ROWS], "score": 1.5,
                               "severity": "Low"})
        store.complete_prediction(rec.prediction_id, scores, alerts, {"threshold": 1.0})
    return store, rec.prediction_id


def _snapshot(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()}


def test_labelled_evaluation_uses_saved_alerts_and_the_same_rules(tmp_path):
    store, pid = _make(tmp_path)
    before = _snapshot(tmp_path / "p" / pid)
    ev = evaluate_prediction(pid, [W1, W2, W3, W4], label_source="manual", store=store)
    direct = evaluate_events([W1, W2], pd.Series([IDX[105], IDX[200]]), IDX[0], IDX[-1])
    m = ev.metrics
    assert ev.labelled and ev.label_source == "manual" and len(ev.labels_sha256) == 64
    assert (m["n_windows"], m["n_detected"], m["n_alerts"], m["n_false_alarms"]) == (2, 1, 2, 1)
    assert (m["n_boundary"], m["n_alerts_excluded"], m["n_windows_outside"]) == (1, 1, 1)
    for k in ("recall", "precision", "f1", "false_alarms_per_day"):
        assert m[k] == pytest.approx(direct[k])
    assert len(store.read_evaluation_table(pid, ev.evaluation_id, "window_table")) == 2
    assert len(store.read_evaluation_table(pid, ev.evaluation_id, "false_alarms")) == 1
    assert _snapshot(tmp_path / "p" / pid) == before  # the prediction itself is untouched


def test_same_labels_return_the_same_evaluation_changed_labels_make_a_new_one(tmp_path):
    store, pid = _make(tmp_path)
    a = evaluate_prediction(pid, [W1, W2], label_source="manual", store=store)
    b = evaluate_prediction(pid, [W2, W1], label_source="manual", store=store)  # order differs
    assert a.evaluation_id == b.evaluation_id and len(store.list_evaluations(pid)) == 1
    c = evaluate_prediction(pid, [W1], label_source="manual", store=store)
    assert c.evaluation_id != a.evaluation_id and len(store.list_evaluations(pid)) == 2


def test_no_labels_is_not_the_same_as_labelled_empty(tmp_path):
    store, pid = _make(tmp_path)
    none = evaluate_prediction(pid, None, label_source="none", store=store)
    empty = evaluate_prediction(pid, [], label_source="manual", store=store)
    assert not none.labelled and none.labels_sha256 is None
    assert not ACCURACY_KEYS & set(none.metrics) and none.metrics["n_alerts"] == 3
    assert empty.labelled and empty.labels_sha256
    assert empty.metrics["n_windows"] == 0 and empty.metrics["n_false_alarms"] == 3
    assert none.evaluation_id != empty.evaluation_id


def test_bad_input_is_refused(tmp_path):
    store, pid = _make(tmp_path)
    naive = (IDX[1].tz_localize(None), IDX[2].tz_localize(None))
    with pytest.raises(ValueError, match="timezone"):
        evaluate_prediction(pid, [naive], label_source="manual", store=store)
    with pytest.raises(ValueError, match="after it ends"):
        evaluate_prediction(pid, [(IDX[5], IDX[2])], label_source="manual", store=store)
    with pytest.raises(ValueError):
        evaluate_prediction(pid, [W1], label_source="none", store=store)
    with pytest.raises(ValueError):
        evaluate_prediction(pid, None, label_source="manual", store=store)
    assert store.list_evaluations(pid) == []
    with pytest.raises(StoreError):
        evaluate_prediction("pred_20261110T060000Z_ab12cd34", [W1], label_source="x", store=store)
    store2, pid2 = _make(tmp_path / "q", complete=False)  # a prediction that never completed
    with pytest.raises(StoreError, match="completed"):
        evaluate_prediction(pid2, [W1], label_source="manual", store=store2)


def _write_labels(root, windows):
    (root / "labels").mkdir(parents=True)
    fmt = "%Y-%m-%d %H:%M:%S.000000"
    data = {KEY: [[s.strftime(fmt), e.strftime(fmt)] for s, e in windows]} if windows else {}
    (root / "labels" / "combined_windows.json").write_text(json.dumps(data))


def test_evaluate_from_nab_attaches_labels_after_the_prediction(tmp_path):
    store, pid = _make(tmp_path)
    root = tmp_path / "nab"
    _write_labels(root, [W1])
    ev = evaluate_from_nab(pid, root, store=store)
    assert ev.label_source == NAB_LABELS and ev.labelled
    assert (ev.metrics["n_windows"], ev.metrics["n_detected"]) == (1, 1)


def test_evaluate_from_nab_without_a_label_file_is_unlabelled(tmp_path):
    store, pid = _make(tmp_path)
    ev = evaluate_from_nab(pid, tmp_path / "nab", store=store)  # no labels/ folder
    assert not ev.labelled and ev.label_source == "none"
    assert not ACCURACY_KEYS & set(ev.metrics)