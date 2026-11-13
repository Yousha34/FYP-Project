import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.learning.registry import list_versions
from src.predictions.evaluation import evaluate_from_nab
from src.predictions.feedback import ALLOWED_UPDATE_MODES, decide_feedback
from src.predictions.feedback_learning import apply_feedback
from src.predictions.service import predict_series
from src.predictions.store import PredictionStore, StoreError
from src.predictions.strategy import load_strategy

SRC_STRATEGY = Path("experiments/strategies/adapt_zscore/v1/strategy.json")
KEY = "syn/s1.csv"
N = 2500
IDX = pd.date_range("2014-04-01", periods=N, freq="5min")
FMT = "%Y-%m-%d %H:%M:%S.000000"


@pytest.fixture
def strategy():
    if not SRC_STRATEGY.exists():
        pytest.skip("adapt_zscore v1 is not saved")
    return replace(load_strategy(SRC_STRATEGY), min_rows=500, percentile=99.0,
                   detector={"model": "iforest", "params": {"n_estimators": 50}})


def _labels(root, a=1745, b=1775):
    (root / "labels").mkdir(exist_ok=True)
    (root / "labels" / "combined_windows.json").write_text(
        json.dumps({KEY: [[IDX[a].strftime(FMT), IDX[b].strftime(FMT)]]}))


def _root(tmp_path):
    rng = np.random.default_rng(0)
    v = 50 + 5 * np.sin(np.arange(N) / 50) + rng.normal(0, 0.5, N)
    v[1750:1770] += 40
    root = tmp_path / "nab"
    (root / "data" / "syn").mkdir(parents=True)
    pd.DataFrame({"timestamp": IDX.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False)
    _labels(root)
    return root


def _decision(tmp_path, strategy, accept=True):
    root, store = _root(tmp_path), PredictionStore(tmp_path / "p")
    pred = predict_series(root, KEY, strategy, store=store)
    assert pred.status == "completed", pred.error
    ev = evaluate_from_nab(pred.prediction_id, root, store=store)
    fb = decide_feedback(
        store, pred.prediction_id, ev.evaluation_id, accept=accept, actor="tester",
        reason="labels reviewed", update_mode=ALLOWED_UPDATE_MODES[0],
        dataset_meta={"dataset_id": "nab"}, current_strategy=strategy, protected=set())
    return root, store, pred.prediction_id, ev.evaluation_id, fb


def _snapshot(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir() if p.is_file()}


def test_accepted_feedback_creates_a_new_linked_learning_run(tmp_path, strategy):
    root, store, pid, eid, fb = _decision(tmp_path, strategy)
    assert fb.decision == "accepted"
    pred_dir = tmp_path / "p" / pid
    ev_file = pred_dir / "evaluations" / f"{eid}.json"
    before, ev_before = _snapshot(pred_dir), ev_file.read_bytes()

    out = apply_feedback(store, pid, fb.feedback_id, root, strategy,
                         learn_base=tmp_path / "learn")
    cfg = json.loads((Path(out["run_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert cfg["series"] == [KEY] and cfg["model"] == "iforest"
    assert cfg["feedback"]["feedback_id"] == fb.feedback_id
    assert cfg["feedback"]["labels_sha256"] == fb.labels_sha256
    assert cfg["feedback"]["parent_strategy"]["hash"] == fb.target_strategy_hash
    assert list_versions(out["run_dir"]) == [1, 2, 3]
    linked = store.read_feedback(pid, fb.feedback_id)
    assert linked.resulting_run_id == out["run_id"] and linked.resulting_version.startswith("v")
    assert _snapshot(pred_dir) == before and ev_file.read_bytes() == ev_before


def test_feedback_can_be_applied_only_once(tmp_path, strategy):
    root, store, pid, _, fb = _decision(tmp_path, strategy)
    apply_feedback(store, pid, fb.feedback_id, root, strategy, learn_base=tmp_path / "learn")
    with pytest.raises(StoreError, match="already applied"):
        apply_feedback(store, pid, fb.feedback_id, root, strategy, learn_base=tmp_path / "learn")
    assert len(list((tmp_path / "learn").iterdir())) == 1


def test_a_rejected_decision_never_starts_learning(tmp_path, strategy):
    root, store, pid, _, fb = _decision(tmp_path, strategy, accept=False)
    with pytest.raises(StoreError, match="accepted"):
        apply_feedback(store, pid, fb.feedback_id, root, strategy, learn_base=tmp_path / "learn")
    assert not (tmp_path / "learn").exists()


def test_changed_labels_stop_the_run(tmp_path, strategy):
    root, store, pid, _, fb = _decision(tmp_path, strategy)
    _labels(root, 1300, 1310)  # the labels file changed after the evaluation
    with pytest.raises(StoreError, match="labels changed"):
        apply_feedback(store, pid, fb.feedback_id, root, strategy, learn_base=tmp_path / "learn")
    assert not (tmp_path / "learn").exists()
    assert store.read_feedback(pid, fb.feedback_id).resulting_run_id is None


def test_a_different_strategy_is_refused(tmp_path, strategy):
    root, store, pid, _, fb = _decision(tmp_path, strategy)
    other = replace(strategy, version=strategy.version + 1)
    with pytest.raises(StoreError, match="differs"):
        apply_feedback(store, pid, fb.feedback_id, root, other, learn_base=tmp_path / "learn")
    assert not (tmp_path / "learn").exists()


def test_linking_is_one_way_and_only_for_accepted(tmp_path, strategy):
    _, store, pid, _, fb = _decision(tmp_path, strategy)
    store.link_feedback(pid, fb.feedback_id, "learn_x", "v1")
    with pytest.raises(StoreError, match="already linked"):
        store.link_feedback(pid, fb.feedback_id, "learn_y", "v2")
    _, store2, pid2, _, rej = _decision(tmp_path / "r", strategy, accept=False)
    with pytest.raises(StoreError, match="accepted"):
        store2.link_feedback(pid2, rej.feedback_id, "learn_x", "v1")