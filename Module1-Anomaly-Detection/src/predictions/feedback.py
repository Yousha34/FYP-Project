from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.learning.rounds import LEARNABLE
from src.predictions.store import PredictionStore
from src.predictions.strategy import Strategy, recipe_hash
from src.predictions.types import FeedbackRecord, new_id, now_iso

ALLOWED_UPDATE_MODES = ("refit_normal_rows",)

@dataclass(frozen=True)
class FeedbackDecision:
    checks: list  # [{"name", "passed", "detail"}]

    @property
    def eligible(self) -> bool:
        return all(c["passed"] for c in self.checks)

    @property
    def reasons(self) -> list[str]:
        return [f"{c['name']}: {c['detail']}" for c in self.checks if not c["passed"]]


def _check(name: str, passed: bool, why_not: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": "ok" if passed else why_not}


def protected_series(split_json: str | Path, dataset_id: str = "nab") -> set[tuple[str, str]]:
    """Series that must never feed learning: the NAB-10 source series (final test) and the
    holdout group (already consumed). The selection group is not protected."""
    data = json.loads(Path(split_json).read_text(encoding="utf-8"))
    return {(dataset_id, k) for k in (*data["source"], *data["holdout"])}


def assess_feedback(evaluation, prediction, *, dataset_meta: dict, current_strategy: Strategy,
                    protected: set, update_mode: str | None,
                    existing=()) -> FeedbackDecision:
    """Can this evaluation be admitted as labelled feedback? Pure: no files, no models."""
    same_strategy = (
        prediction.strategy_id == current_strategy.strategy_id
        and prediction.strategy_version == current_strategy.version
        and prediction.strategy_hash == recipe_hash(current_strategy))
    checks = [
        _check("evaluation_belongs_to_prediction",
               evaluation.prediction_id == prediction.prediction_id,
               "the evaluation is for a different prediction"),
        _check("prediction_completed", prediction.status == "completed",
               f"the prediction is '{prediction.status}'"),
        _check("labelled", evaluation.labelled and evaluation.label_source != "none",
               "an unlabelled evaluation cannot be accepted as labelled feedback"),
        _check("labels_fingerprint", bool(evaluation.labels_sha256),
               "the evaluation has no labels hash, so the labels cannot be verified"),
        _check("dataset_matches", dataset_meta.get("dataset_id") == prediction.dataset_id,
               f"dataset '{dataset_meta.get('dataset_id')}' differs from the prediction's "
               f"'{prediction.dataset_id}'"),
        _check("same_strategy_version", same_strategy,
               "the prediction was made by a different strategy version or recipe"),
        _check("model_has_training_step",
               current_strategy.detector.get("model") in LEARNABLE,
               f"'{current_strategy.detector.get('model')}' has no training step: "
               "nothing can be learned from feedback"),
        _check("not_protected", (prediction.dataset_id, prediction.series_key) not in protected,
               "this series belongs to a protected set (final test or consumed holdout)"),
        _check("update_mode_declared", update_mode in ALLOWED_UPDATE_MODES,
               f"update mode must be one of {ALLOWED_UPDATE_MODES}, got {update_mode!r}"),
        _check("not_already_accepted",
               not any(f.decision == "accepted" for f in existing),
               "this evaluation was already accepted"),
    ]
    return FeedbackDecision(checks)


def decide_feedback(store: PredictionStore, prediction_id: str, evaluation_id: str, *,
                    accept: bool, actor: str, reason: str, update_mode: str | None,
                    dataset_meta: dict, current_strategy: Strategy,
                    protected: set) -> FeedbackRecord:
    """Record the decision (always saved). Accepting something not eligible is saved as
    'rejected' with the failed checks. Nothing about the prediction or evaluation changes."""
    if not actor.strip():
        raise ValueError("a decision needs an actor (who or what decided)")
    if not reason.strip():
        raise ValueError("a decision needs a reason")
    prediction = store.read_prediction(prediction_id)
    evaluation = store.read_evaluation(prediction_id, evaluation_id)  # StoreError if missing
    existing = [f for f in store.list_feedback(prediction_id) if f.evaluation_id == evaluation_id]
    assessment = assess_feedback(evaluation, prediction, dataset_meta=dataset_meta,
                                 current_strategy=current_strategy, protected=protected,
                                 update_mode=update_mode, existing=existing)
    if accept and assessment.eligible:
        decision, why = "accepted", reason
    elif accept:
        decision, why = "rejected", "not eligible: " + "; ".join(assessment.reasons)
    else:
        decision, why = "rejected", reason
    record = FeedbackRecord(
        feedback_id=new_id("fb"), evaluation_id=evaluation_id, prediction_id=prediction_id,
        decision=decision, reason=why, created_at=now_iso(), actor=actor,
        update_mode=update_mode, labels_sha256=evaluation.labels_sha256,
        target_strategy_id=prediction.strategy_id,
        target_strategy_version=prediction.strategy_version,
        target_strategy_hash=prediction.strategy_hash, checks=assessment.checks)
    store.save_feedback(record)
    return record