import hashlib

import numpy as np
import pandas as pd
import pytest

from src.predictions import store as stm
from src.predictions.store import PredictionStore, StoreError
from src.predictions.types import (
    EvaluationRecord,
    FeedbackRecord,
    PredictionRecord,
    new_id,
    now_iso,
)

T0 = pd.Timestamp("2014-01-01", tz="UTC")
IDX = pd.date_range(T0, periods=5, freq="5min")


def _rec(**kw):
    base = {"prediction_id": new_id("pred"), "dataset_id": "nab", "series_key": "syn/x.csv",
            "input_sha256": hashlib.sha256(b"x").hexdigest(), "strategy_id": "adapt_zscore",
            "strategy_version": 1, "strategy_hash": "h" * 64, "execution_policy": "adapt",
            "created_at": now_iso()}
    base.update(kw)
    return PredictionRecord(**base)


def _scores():
    return pd.DataFrame({"time": IDX, "score": np.linspace(0.1, 2.0, 5), "threshold": 1.0,
                         "flagged": [False, False, False, True, True]})


def _alerts():
    return pd.DataFrame({"time": [IDX[3]], "score": [1.5], "severity": ["Low"]})


def _eval(pid, **kw):
    base = {"evaluation_id": new_id("eval"), "prediction_id": pid, "label_source": "windows_csv",
            "labels_sha256": hashlib.sha256(b"labels").hexdigest(), "labelled": True,
            "evaluated_at": now_iso(), "metrics": {"f1": 0.5, "n_windows": 1}}
    base.update(kw)
    return EvaluationRecord(**base)


def _completed(tmp_path):
    store = PredictionStore(tmp_path / "p")
    rec = _rec()
    store.create_prediction(rec)
    store.complete_prediction(rec.prediction_id, _scores(), _alerts(), {"threshold": 1.0})
    return store, rec.prediction_id


def _snapshot(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()}


# ---- records ----

def test_ids_are_unique_and_well_formed():
    a, b = new_id("pred"), new_id("pred")
    assert a != b and stm._ID.match(a)


def test_record_validation():
    with pytest.raises(ValueError):
        _rec(status="done")
    with pytest.raises(ValueError):
        _rec(input_sha256="short")
    with pytest.raises(ValueError):
        _rec(status="failed")  # no error message
    with pytest.raises(ValueError):  # unlabelled evaluation must not carry accuracy numbers
        _eval("pred_20261110T060000Z_ab12cd34", labelled=False, label_source="none",
              labels_sha256=None, metrics={"f1": 0.5})
    with pytest.raises(ValueError):  # labelled evaluation needs provenance
        _eval("pred_20261110T060000Z_ab12cd34", labels_sha256=None)
    ok = _eval("pred_20261110T060000Z_ab12cd34", labelled=False, label_source="none",
               labels_sha256=None, metrics={"n_alerts": 3, "alerts_per_day": 1.0})
    assert not ok.labelled


# ---- predictions ----

def test_prediction_roundtrip_with_verified_outputs(tmp_path):
    store, pid = _completed(tmp_path)
    rec = store.read_prediction(pid)
    assert rec.status == "completed" and set(rec.artifacts) == {"scores.csv", "alerts.csv"}
    assert rec.details == {"threshold": 1.0}
    scores, alerts = store.read_outputs(pid)
    pd.testing.assert_frame_equal(scores, _scores(), check_dtype=False)
    pd.testing.assert_frame_equal(alerts, _alerts(), check_dtype=False)
    assert [r.prediction_id for r in store.list_predictions()] == [pid]


def test_a_prediction_exists_without_labels_or_evaluation(tmp_path):
    store, pid = _completed(tmp_path)
    assert store.list_evaluations(pid) == [] and store.list_feedback(pid) == []


def test_duplicate_id_is_refused(tmp_path):
    store = PredictionStore(tmp_path / "p")
    rec = _rec()
    store.create_prediction(rec)
    with pytest.raises(FileExistsError):
        store.create_prediction(rec)


def test_lifecycle_is_one_way(tmp_path):
    store, pid = _completed(tmp_path)
    with pytest.raises(StoreError):
        store.complete_prediction(pid, _scores(), _alerts(), {})
    with pytest.raises(StoreError):
        store.fail_prediction(pid, "late")
    store2 = PredictionStore(tmp_path / "q")
    rec = _rec()
    store2.create_prediction(rec)
    failed = store2.fail_prediction(rec.prediction_id, "series too short")
    assert failed.status == "failed" and failed.error == "series too short"
    with pytest.raises(StoreError):
        store2.read_outputs(rec.prediction_id)
    with pytest.raises(StoreError):
        store2.complete_prediction(rec.prediction_id, _scores(), _alerts(), {})


def test_wrong_output_columns_are_refused(tmp_path):
    store = PredictionStore(tmp_path / "p")
    rec = _rec()
    store.create_prediction(rec)
    with pytest.raises(StoreError):
        store.complete_prediction(rec.prediction_id, _scores().drop(columns=["flagged"]),
                                  _alerts(), {})
    assert store.read_prediction(rec.prediction_id).status == "created"


def test_a_failed_write_never_looks_like_success(tmp_path, monkeypatch):
    store = PredictionStore(tmp_path / "p")
    rec = _rec()
    store.create_prediction(rec)
    real, calls = stm._write_csv, {"n": 0}

    def flaky(path, df):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real(path, df)

    monkeypatch.setattr(stm, "_write_csv", flaky)
    with pytest.raises(OSError, match="disk full"):
        store.complete_prediction(rec.prediction_id, _scores(), _alerts(), {})
    assert store.read_prediction(rec.prediction_id).status == "created"
    with pytest.raises(StoreError):
        store.read_outputs(rec.prediction_id)
    done = store.complete_prediction(rec.prediction_id, _scores(), _alerts(), {})  # retry works
    assert done.status == "completed"


def test_tampered_output_is_detected(tmp_path):
    store, pid = _completed(tmp_path)
    (tmp_path / "p" / pid / "scores.csv").write_text("time,score,threshold,flagged\n",
                                                     encoding="utf-8")
    with pytest.raises(StoreError, match="changed"):
        store.read_outputs(pid)


def test_corrupt_manifest_raises_instead_of_returning_nothing(tmp_path):
    store, pid = _completed(tmp_path)
    (tmp_path / "p" / pid / "prediction.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(StoreError):
        store.read_prediction(pid)
    with pytest.raises(StoreError):
        store.list_predictions()


def test_unexpected_folder_is_reported(tmp_path):
    store, _ = _completed(tmp_path)
    (tmp_path / "p" / "stray").mkdir()
    with pytest.raises(StoreError):
        store.list_predictions()


def test_ids_cannot_escape_the_store(tmp_path):
    store = PredictionStore(tmp_path / "p")
    for bad in ("../x", "pred_x", "", "pred_20261110T060000Z_ab12cd34/../.."):
        with pytest.raises(StoreError):
            store.read_prediction(bad)


# ---- evaluations ----

def test_evaluation_is_separate_and_leaves_the_prediction_untouched(tmp_path):
    store, pid = _completed(tmp_path)
    before = _snapshot(tmp_path / "p" / pid)
    ev = _eval(pid)
    table = pd.DataFrame({"window_start": ["a"], "caught": [True]})
    saved = store.save_evaluation(ev, {"window_table": table})
    assert saved.tables == ["window_table"]
    assert _snapshot(tmp_path / "p" / pid) == before  # prediction files byte-identical
    assert store.read_evaluation(pid, ev.evaluation_id) == saved
    pd.testing.assert_frame_equal(
        store.read_evaluation_table(pid, ev.evaluation_id, "window_table"), table)
    assert [e.evaluation_id for e in store.list_evaluations(pid)] == [ev.evaluation_id]
    with pytest.raises(FileExistsError):
        store.save_evaluation(ev)


def test_only_a_completed_prediction_can_be_evaluated(tmp_path):
    store = PredictionStore(tmp_path / "p")
    rec = _rec()
    store.create_prediction(rec)
    with pytest.raises(StoreError):
        store.save_evaluation(_eval(rec.prediction_id))
    with pytest.raises(StoreError):
        store.save_evaluation(_eval("pred_20261110T060000Z_ab12cd34"))  # does not exist


def test_unlabelled_evaluation_is_stored_without_accuracy(tmp_path):
    store, pid = _completed(tmp_path)
    ev = _eval(pid, labelled=False, label_source="none", labels_sha256=None,
               metrics={"n_alerts": 1, "alerts_per_day": 0.5})
    store.save_evaluation(ev)
    assert store.read_evaluation(pid, ev.evaluation_id).labelled is False


def test_bad_table_name_is_refused(tmp_path):
    store, pid = _completed(tmp_path)
    with pytest.raises(StoreError):
        store.save_evaluation(_eval(pid), {"../evil": pd.DataFrame({"a": [1]})})


# ---- feedback ----

def test_feedback_needs_an_existing_evaluation(tmp_path):
    store, pid = _completed(tmp_path)
    ev = _eval(pid)
    store.save_evaluation(ev)
    fb = FeedbackRecord(feedback_id=new_id("fb"), evaluation_id=ev.evaluation_id,
                        prediction_id=pid, decision="pending", reason="not reviewed yet",
                        created_at=now_iso())
    store.save_feedback(fb)
    assert store.list_feedback(pid) == [fb]
    with pytest.raises(FileExistsError):
        store.save_feedback(fb)
    orphan = FeedbackRecord(feedback_id=new_id("fb"), evaluation_id=new_id("eval"),
                            prediction_id=pid, decision="pending", reason="x",
                            created_at=now_iso())
    with pytest.raises(StoreError):
        store.save_feedback(orphan)
    with pytest.raises(ValueError):
        FeedbackRecord(feedback_id=new_id("fb"), evaluation_id=ev.evaluation_id,
                       prediction_id=pid, decision="maybe", reason="x", created_at=now_iso())