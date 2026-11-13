from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime

SCHEMA_VERSION = 1
PREDICTION_STATUSES = ("created", "completed", "failed")
FEEDBACK_DECISIONS = ("pending", "accepted", "rejected")
# Keys that only exist when real labels were used. An unlabelled evaluation must not carry them.
ACCURACY_KEYS = frozenset({"precision", "recall", "f1", "false_alarms_per_day", "n_false_alarms",
                           "n_true_alerts", "n_detected", "n_windows"})


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def new_id(prefix: str) -> str:
    """e.g. pred_20261110T060000Z_ab12cd34 (sorts by time)."""
    return f"{prefix}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}"


@dataclass(frozen=True)
class PredictionRecord:
    """What the system predicted. Never contains labels or accuracy numbers."""
    prediction_id: str
    dataset_id: str
    series_key: str
    input_sha256: str
    strategy_id: str
    strategy_version: int
    strategy_hash: str
    execution_policy: str
    created_at: str
    status: str = "created"  # created | completed | failed
    artifacts: dict = field(default_factory=dict)  # file name -> sha256 (set on completion)
    details: dict = field(default_factory=dict)  # threshold, layout boundaries, counts, ...
    error: str | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.status not in PREDICTION_STATUSES:
            raise ValueError(f"status must be one of {PREDICTION_STATUSES}")
        if len(self.input_sha256) != 64:
            raise ValueError("input_sha256 must be a 64-character sha256 hex digest")
        if self.status == "failed" and not self.error:
            raise ValueError("a failed prediction needs an error message")


@dataclass(frozen=True)
class EvaluationRecord:
    """Ground truth compared with a stored prediction. Separate from the prediction."""
    evaluation_id: str
    prediction_id: str
    label_source: str  # "none" | "label_column" | "windows_csv" | ...
    labels_sha256: str | None
    labelled: bool
    evaluated_at: str
    metrics: dict = field(default_factory=dict)
    tables: list = field(default_factory=list)  # names of the detail tables saved with it
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.labelled and (self.label_source == "none" or not self.labels_sha256):
            raise ValueError("a labelled evaluation needs a label source and a labels hash")
        if not self.labelled and ACCURACY_KEYS & set(self.metrics):
            raise ValueError("an unlabelled evaluation cannot carry accuracy metrics")


@dataclass(frozen=True)
class FeedbackRecord:
    """Decision about letting an evaluated series into future learning."""
    feedback_id: str
    evaluation_id: str
    prediction_id: str
    decision: str  # pending | accepted | rejected
    reason: str
    created_at: str
    resulting_run_id: str | None = None
    resulting_version: str | None = None
    actor: str = ""
    update_mode: str | None = None
    labels_sha256: str | None = None
    target_strategy_id: str | None = None
    target_strategy_version: int | None = None
    target_strategy_hash: str | None = None
    checks: list = field(default_factory=list)  # [{"name", "passed", "detail"}]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if self.decision not in FEEDBACK_DECISIONS:
            raise ValueError(f"decision must be one of {FEEDBACK_DECISIONS}")
        if self.decision == "accepted" and not (
                self.actor and self.update_mode and self.labels_sha256):
            raise ValueError("an accepted decision needs an actor, an update mode "
                             "and a labels hash")