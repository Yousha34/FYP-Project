import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.datasets.labels import labels_for_series
from src.evaluation.events import drop_alerts_in_windows, evaluate_events
from src.experiments import gen_policies as gp
from src.learning.registry import (
    RegistryError,
    check_lineage,
    list_versions,
    promote_version,
    read_active,
    read_meta,
    rollback_active,
)
from src.learning.rounds import run_learning
from src.predictions.evaluation import evaluate_from_nab, labels_hash
from src.predictions.feedback import ALLOWED_UPDATE_MODES, decide_feedback
from src.predictions.feedback_learning import apply_feedback
from src.predictions.service import predict_series
from src.predictions.store import PredictionStore
from src.predictions.strategy import load_strategy, recipe_hash, save_strategy
from src.preprocessing.split import split_windows

SRC_STRATEGY = Path("experiments/strategies/adapt_zscore/v1/strategy.json")
HIST, HELD = "syn/hist.csv", "syn/held.csv"
N = 2500
IDX = pd.date_range("2014-04-01", periods=N, freq="5min")
FMT = "%Y-%m-%d %H:%M:%S.000000"
EVIDENCE = {"passed": True, "reason": "criteria met on a separate validation chunk"}


def _write_series(root, key, seed):
    rng = np.random.default_rng(seed)
    v = 50 + 5 * np.sin(np.arange(N) / 50) + rng.normal(0, 0.5, N)
    v[1750:1770] += 40  # an anomaly in the predicted region and in the learning part
    path = root / "data" / key
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": IDX.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        path, index=False)


def _tree(d, skip=()):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(d).rglob("*"))
            if p.is_file() and not set(skip) & set(p.relative_to(d).parts)}


@pytest.fixture
def strategy():
    if not SRC_STRATEGY.exists():
        pytest.skip("adapt_zscore v1 is not saved")
    return replace(load_strategy(SRC_STRATEGY), min_rows=500, percentile=99.0,
                   detector={"model": "iforest", "params": {"n_estimators": 50}})


def test_full_lifecycle(tmp_path, strategy, monkeypatch):
    # data: one historical series and one held-out series, with labels kept apart
    root_l = tmp_path / "with_labels"
    for i, key in enumerate((HIST, HELD)):
        _write_series(root_l, key, seed=i)
    (root_l / "labels").mkdir()
    window = [[IDX[1745].strftime(FMT), IDX[1775].strftime(FMT)]]
    (root_l / "labels" / "combined_windows.json").write_text(
        json.dumps({HIST: window, HELD: window}))
    root_n = tmp_path / "no_labels"  # what the prediction service is allowed to see
    shutil.copytree(root_l / "data", root_n / "data")
    assert not (root_n / "labels").exists()

    # 1. train/select on the historical series only
    hist = run_learning(root_l, [HIST], "iforest", {"n_estimators": 50}, 99.0, dataset_id="syn",
                        base=tmp_path / "learn_hist")
    hist_cfg = json.loads((Path(hist["run_dir"]) / "config.json").read_text(encoding="utf-8"))
    assert hist_cfg["series"] == [HIST] and HELD not in hist_cfg["series"]
    hist_before = _tree(hist["run_dir"])

    # 2. freeze and persist a strategy, then use the reloaded copy
    path = save_strategy(strategy, tmp_path / "strategies")
    frozen = load_strategy(path)
    assert recipe_hash(frozen) == recipe_hash(strategy)
    strategy_sha = hashlib.sha256(path.read_bytes()).hexdigest()

    # 3. predict on the held-out series with labels unreachable
    store = PredictionStore(tmp_path / "predictions")

    def boom(*a, **k):
        raise AssertionError("labels were read during prediction")

    with monkeypatch.context() as m:
        m.setattr(gp, "labels_for_series", boom)
        pred = predict_series(root_n, HELD, frozen, store=store)
    assert pred.status == "completed", pred.error
    pid = pred.prediction_id

    # 4. the prediction, its hashes and outputs exist before any label is attached
    assert pred.input_sha256 == hashlib.sha256((root_n / "data" / HELD).read_bytes()).hexdigest()
    assert pred.strategy_hash == recipe_hash(frozen)
    scores, alerts = store.read_outputs(pid)
    assert store.list_evaluations(pid) == [] and len(alerts) >= 1

    # 5. attach the ground truth separately; metrics come from the persisted alerts
    ev = evaluate_from_nab(pid, root_l, store=store)
    windows, _ = labels_for_series(root_l / "labels" / "combined_windows.json", HELD)
    assert ev.labelled and ev.labels_sha256 == labels_hash(windows)
    period = pd.DataFrame({"x": 0}, index=pd.DatetimeIndex(scores["time"]))
    inside, boundary = split_windows(windows, period)
    kept, _dropped = drop_alerts_in_windows(alerts, boundary)
    direct = evaluate_events(inside, kept["time"], scores["time"].iloc[0], scores["time"].iloc[-1])
    for k in ("n_windows", "n_detected", "n_false_alarms", "n_alerts"):
        assert ev.metrics[k] == direct[k]
    pred_dir = tmp_path / "predictions" / pid
    frozen_files = _tree(pred_dir, skip=("feedback",))

    # 6. feedback eligibility: unlabelled and protected data are rejected
    meta = {"dataset_id": "nab"}
    mode = ALLOWED_UPDATE_MODES[0]
    pred2 = predict_series(root_n, HELD, frozen, store=store)
    ev2 = evaluate_from_nab(pred2.prediction_id, root_n, store=store)  # no labels exist here
    assert not ev2.labelled
    rej1 = decide_feedback(store, pred2.prediction_id, ev2.evaluation_id, accept=True,
                           actor="tester", reason="try", update_mode=mode, dataset_meta=meta,
                           current_strategy=frozen, protected=set())
    assert rej1.decision == "rejected" and "unlabelled" in rej1.reason
    rej2 = decide_feedback(store, pid, ev.evaluation_id, accept=True, actor="tester",
                           reason="try", update_mode=mode, dataset_meta=meta,
                           current_strategy=frozen, protected={("nab", HELD)})
    assert rej2.decision == "rejected" and "protected" in rej2.reason

    # 7. accepted -> a NEW learning run with lineage; promotion needs separate validation
    fb = decide_feedback(store, pid, ev.evaluation_id, accept=True, actor="tester",
                         reason="labels reviewed", update_mode=mode, dataset_meta=meta,
                         current_strategy=frozen, protected=set())
    assert fb.decision == "accepted"
    out = apply_feedback(store, pid, fb.feedback_id, root_l, frozen,
                         learn_base=tmp_path / "learn_fb")
    run_dir = out["run_dir"]
    assert run_dir != hist["run_dir"] and check_lineage(run_dir) == []
    cfg = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    assert cfg["feedback"]["feedback_id"] == fb.feedback_id and cfg["series"] == [HELD]
    active = read_active(run_dir)
    other = next(v for v in list_versions(run_dir) if v != active)
    n_train = read_meta(run_dir, other)["n_train_chunks"]
    with pytest.raises(RegistryError, match="overlaps"):
        promote_version(run_dir, other, {**EVIDENCE, "validation_chunk": n_train})
    assert read_active(run_dir) == active  # a failed promotion changed nothing
    promote_version(run_dir, other, {**EVIDENCE, "validation_chunk": n_train + 1})
    assert read_active(run_dir) == other
    rollback_active(run_dir, active, "back to the earlier champion")
    assert read_active(run_dir) == active and check_lineage(run_dir) == []

    # 8. reopen the original prediction/evaluation/strategy/historical run: all unchanged
    assert _tree(pred_dir, skip=("feedback",)) == frozen_files
    assert store.read_evaluation(pid, ev.evaluation_id) == ev
    store.read_outputs(pid)  # hashes still verify
    assert hashlib.sha256(path.read_bytes()).hexdigest() == strategy_sha
    assert _tree(hist["run_dir"]) == hist_before