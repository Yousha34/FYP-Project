import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.predictions.feedback import (
    ALLOWED_UPDATE_MODES,
    decide_feedback,
    protected_series,
)
from src.predictions.store import PredictionStore, StoreError
from src.predictions.strategy import load_strategy, recipe_hash
from src.predictions.types import (
    EvaluationRecord,
    FeedbackRecord,
    PredictionRecord,
    new_id,
    now_iso,
)

SRC_STRATEGY = Path("experiments/strategies/adapt_zscore/v1/strategy.json")
KEY = "syn/x.csv"
MODE = ALLOWED_UPDATE_MODES[0]
META = {"dataset_id": "nab"}
IDX = pd.date_range("2014-01-01", periods=10, freq="5min", tz="UTC")


@pytest.fixture
def strategy():
    if not SRC_STRATEGY.exists():
        pytest.skip("adapt_zscore v1 is not saved")
    return replace(load_strategy(SRC_STRATEGY),
                   detector={"model": "iforest", "params": {"n_estimators": 50}})


def _setup(tmp_path, strategy, *, labelled=True):
    store = PredictionStore(tmp_path / "p")
    pred = PredictionRecord(
        prediction_id=new_id("pred"), dataset_id="nab", series_key=KEY,
        input_sha256="a" * 64, strategy_id=strategy.strategy_id,
        strategy_version=strategy.version, strategy_hash=recipe_hash(strategy),
        execution_policy="adapt", created_at=now_iso())
    store.create_prediction(pred)
    scores = pd.DataFrame({"time": IDX, "score": np.full(10, 0.5), "threshold": 1.0,
                           "flagged": False})
    alerts = pd.DataFrame({"time": [IDX[3]], "score": [1.5], "severity": ["Low"]})
    store.complete_prediction(pred.prediction_id, scores, alerts, {"threshold": 1.0})
    if labelled:
        ev = EvaluationRecord(
            evaluation_id=new_id("eval"), prediction_id=pred.prediction_id,
            label_source="manual", labels_sha256=hashlib.sha256(b"l").hexdigest(),
            labelled=True, evaluated_at=now_iso(), metrics={"f1": 0.5})
    else:
        ev = EvaluationRecord(
            evaluation_id=new_id("eval"), prediction_id=pred.prediction_id,
            label_source="none", labels_sha256=None, labelled=False,
            evaluated_at=now_iso(), metrics={"n_alerts": 1})
    store.save_evaluation(ev)
    return store, pred.prediction_id, ev.evaluation_id


def _decide(store, pid, eid, strategy, **kw):
    args = {"accept": True, "actor": "tester", "reason": "labels look right",
            "update_mode": MODE, "dataset_meta": META, "current_strategy": strategy,
            "protected": set()}
    args.update(kw)
    return decide_feedback(store, pid, eid, **args)


def _snapshot(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()}


def test_eligible_feedback_is_accepted_saved_and_changes_nothing_else(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    pred_dir = tmp_path / "p" / pid
    ev_file = pred_dir / "evaluations" / f"{eid}.json"
    before, ev_before = _snapshot(pred_dir), ev_file.read_bytes()
    rec = _decide(store, pid, eid, strategy)
    assert rec.decision == "accepted" and rec.actor == "tester" and rec.update_mode == MODE
    assert rec.labels_sha256 == store.read_evaluation(pid, eid).labels_sha256
    assert (rec.target_strategy_id, rec.target_strategy_version) == (
        strategy.strategy_id, strategy.version)
    assert all(c["passed"] for c in rec.checks)
    assert store.list_feedback(pid) == [rec]
    assert _snapshot(pred_dir) == before and ev_file.read_bytes() == ev_before


def test_unlabelled_evaluation_cannot_be_accepted_but_the_attempt_is_recorded(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy, labelled=False)
    rec = _decide(store, pid, eid, strategy)
    assert rec.decision == "rejected" and "unlabelled" in rec.reason
    assert store.list_feedback(pid)[0].decision == "rejected"


def test_protected_series_is_rejected(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    rec = _decide(store, pid, eid, strategy, protected={("nab", KEY)})
    assert rec.decision == "rejected" and "protected" in rec.reason


def test_a_different_strategy_version_is_rejected(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    rec = _decide(store, pid, eid, replace(strategy, version=strategy.version + 1))
    assert rec.decision == "rejected" and "different strategy" in rec.reason


def test_update_mode_must_be_declared_and_known(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    assert _decide(store, pid, eid, strategy, update_mode=None).decision == "rejected"
    assert _decide(store, pid, eid, strategy, update_mode="magic").decision == "rejected"
    assert _decide(store, pid, eid, strategy).decision == "accepted"  # still possible later


def test_dataset_mismatch_is_rejected(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    rec = _decide(store, pid, eid, strategy, dataset_meta={"dataset_id": "other"})
    assert rec.decision == "rejected" and "dataset" in rec.reason


def test_an_evaluation_is_accepted_only_once(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    assert _decide(store, pid, eid, strategy).decision == "accepted"
    again = _decide(store, pid, eid, strategy)
    assert again.decision == "rejected" and "already accepted" in again.reason
    assert [f.decision for f in store.list_feedback(pid)].count("accepted") == 1


def test_explicit_rejection_is_saved_and_can_be_followed_by_acceptance(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    rej = _decide(store, pid, eid, strategy, accept=False, reason="labels not reviewed yet")
    assert rej.decision == "rejected" and rej.reason == "labels not reviewed yet"
    assert _decide(store, pid, eid, strategy).decision == "accepted"
    assert len(store.list_feedback(pid)) == 2


def test_actor_and_reason_are_required_and_the_evaluation_must_exist(tmp_path, strategy):
    store, pid, eid = _setup(tmp_path, strategy)
    with pytest.raises(ValueError, match="actor"):
        _decide(store, pid, eid, strategy, actor=" ")
    with pytest.raises(ValueError, match="reason"):
        _decide(store, pid, eid, strategy, reason="")
    with pytest.raises(StoreError):
        _decide(store, pid, new_id("eval"), strategy)
    assert store.list_feedback(pid) == []


def test_an_accepted_record_needs_provenance():
    with pytest.raises(ValueError, match="accepted"):
        FeedbackRecord(feedback_id=new_id("fb"), evaluation_id=new_id("eval"),
                       prediction_id=new_id("pred"), decision="accepted", reason="x",
                       created_at=now_iso())


def test_protected_series_comes_from_the_split_file(tmp_path):
    split = {"source": ["a/1.csv"], "selection": ["b/2.csv"], "holdout": ["c/3.csv"]}
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split))
    assert protected_series(path) == {("nab", "a/1.csv"), ("nab", "c/3.csv")}
    with pytest.raises(FileNotFoundError):
        protected_series(tmp_path / "missing.json")

def test_a_stateless_model_cannot_learn_from_feedback(tmp_path):
    if not SRC_STRATEGY.exists():
        pytest.skip("adapt_zscore v1 is not saved")
    zs = load_strategy(SRC_STRATEGY)  # zscore: nothing to train
    store, pid, eid = _setup(tmp_path, zs)
    rec = _decide(store, pid, eid, zs)
    assert rec.decision == "rejected" and "no training step" in rec.reason