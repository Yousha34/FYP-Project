from __future__ import annotations

from pathlib import Path

from src.datasets.labels import labels_for_series
from src.learning.registry import read_active
from src.learning.rounds import LEARN_BASE, LEARNABLE, run_learning
from src.predictions.evaluation import labels_hash
from src.predictions.store import PredictionStore, StoreError
from src.predictions.strategy import Strategy, recipe_hash


def apply_feedback(store: PredictionStore, prediction_id: str, feedback_id: str,
                   root: str | Path, strategy: Strategy, *, learn_base: str | Path = LEARN_BASE,
                   progress=None) -> dict:
    """Turn an ACCEPTED feedback decision into a new learning run (the only route from a
    prediction evaluation into learning). Never changes the strategy, prediction or evaluation.
    The new run's own gate (a later chunk than the training chunks) decides its champion."""
    fb = store.read_feedback(prediction_id, feedback_id)
    if fb.decision != "accepted":
        raise StoreError("only an accepted feedback decision can start learning")
    if fb.resulting_run_id is not None:
        raise StoreError(f"already applied: learning run {fb.resulting_run_id}")
    if (strategy.strategy_id, strategy.version, recipe_hash(strategy)) != (
            fb.target_strategy_id, fb.target_strategy_version, fb.target_strategy_hash):
        raise StoreError("this strategy differs from the one the feedback was accepted for")
    model = strategy.detector["model"]
    if model not in LEARNABLE:
        raise StoreError(f"'{model}' has no training step")

    pred = store.read_prediction(prediction_id)
    windows, labelled = labels_for_series(Path(root) / "labels" / "combined_windows.json",
                                          pred.series_key)
    if not labelled or labels_hash(windows) != fb.labels_sha256:
        raise StoreError("the labels changed since the evaluation: evaluate again and decide "
                         "again")

    provenance = {
        "feedback_id": fb.feedback_id, "evaluation_id": fb.evaluation_id,
        "prediction_id": fb.prediction_id, "labels_sha256": fb.labels_sha256,
        "update_mode": fb.update_mode, "actor": fb.actor,
        "parent_strategy": {"id": fb.target_strategy_id, "version": fb.target_strategy_version,
                            "hash": fb.target_strategy_hash}}
    result = run_learning(root, [pred.series_key], model, strategy.detector.get("params", {}),
                          strategy.percentile, alerts=dict(strategy.alert_policy),
                          dataset_id=pred.dataset_id, base=learn_base, progress=progress,
                          feedback=provenance)
    champion = read_active(result["run_dir"])
    linked = store.link_feedback(prediction_id, feedback_id, result["run_id"], f"v{champion}")
    return {"run_id": result["run_id"], "run_dir": result["run_dir"],
            "champion_version": champion, "feedback": linked}