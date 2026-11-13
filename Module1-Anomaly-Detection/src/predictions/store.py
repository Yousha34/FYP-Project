from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from src.learning.registry import jsonable
from src.predictions.types import EvaluationRecord, FeedbackRecord, PredictionRecord

PREDICTION_BASE = Path("experiments/predictions")
SCORE_COLUMNS = ["time", "score", "threshold", "flagged"]
ALERT_COLUMNS = ["time", "score", "severity"]
_ID = re.compile(r"^[a-z]+_\d{8}T\d{6}Z_[0-9a-f]{8}$")
_TABLE = re.compile(r"^[a-z][a-z_]*$")


class StoreError(Exception):
    """Missing, corrupt, tampered or out-of-order data. Never swallowed into an empty result."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, df: pd.DataFrame) -> str:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return _sha(path)


def _dump(record) -> str:
    return json.dumps(jsonable(asdict(record)), indent=2)


def _load(cls, path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise StoreError(f"not found: {path}") from e
    except json.JSONDecodeError as e:
        raise StoreError(f"corrupt JSON: {path}") from e
    try:
        return cls(**data)
    except (TypeError, ValueError) as e:
        raise StoreError(f"{path}: {e}") from e


def _check_id(value: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise StoreError(f"invalid id: {value!r}")
    return value


class PredictionStore:
    """File-backed repository. Each prediction is one folder; nothing is ever overwritten
    except the single created -> completed|failed transition of its manifest."""

    def __init__(self, root: str | Path = PREDICTION_BASE):
        self.root = Path(root)

    # ---- paths ----
    def _dir(self, prediction_id: str) -> Path:
        d = (self.root / _check_id(prediction_id)).resolve()
        if d.parent != self.root.resolve():
            raise StoreError(f"path escapes the store: {prediction_id!r}")
        return d

    # ---- predictions ----
    def create_prediction(self, record: PredictionRecord) -> None:
        if record.status != "created" or record.artifacts:
            raise StoreError("a new prediction must start as 'created' without artifacts")
        d = self._dir(record.prediction_id)
        self.root.mkdir(parents=True, exist_ok=True)
        d.mkdir(exist_ok=False)  # FileExistsError for a duplicate id
        _write_text(d / "prediction.json", _dump(record))

    def read_prediction(self, prediction_id: str) -> PredictionRecord:
        return _load(PredictionRecord, self._dir(prediction_id) / "prediction.json")

    def complete_prediction(self, prediction_id: str, scores: pd.DataFrame, alerts: pd.DataFrame,
                            details: dict) -> PredictionRecord:
        """Write both outputs, then (last) flip the manifest to 'completed'."""
        rec = self.read_prediction(prediction_id)
        if rec.status != "created":
            raise StoreError(f"prediction is '{rec.status}', only 'created' can be completed")
        if list(scores.columns) != SCORE_COLUMNS:
            raise StoreError(f"scores need columns {SCORE_COLUMNS}")
        if list(alerts.columns) != ALERT_COLUMNS:
            raise StoreError(f"alerts need columns {ALERT_COLUMNS}")
        d = self._dir(prediction_id)
        artifacts = {"scores.csv": _write_csv(d / "scores.csv", scores),
                     "alerts.csv": _write_csv(d / "alerts.csv", alerts)}
        done = replace(rec, status="completed", artifacts=artifacts, details=jsonable(details))
        _write_text(d / "prediction.json", _dump(done))
        return done

    def fail_prediction(self, prediction_id: str, error: str) -> PredictionRecord:
        rec = self.read_prediction(prediction_id)
        if rec.status != "created":
            raise StoreError(f"prediction is '{rec.status}', only 'created' can fail")
        failed = replace(rec, status="failed", error=error)
        _write_text(self._dir(prediction_id) / "prediction.json", _dump(failed))
        return failed

    def read_outputs(self, prediction_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(scores, alerts) of a completed prediction, verified against the recorded hashes."""
        rec = self.read_prediction(prediction_id)
        if rec.status != "completed":
            raise StoreError(f"prediction is '{rec.status}': it has no outputs")
        d = self._dir(prediction_id)
        for name, digest in rec.artifacts.items():
            p = d / name
            if not p.exists() or _sha(p) != digest:
                raise StoreError(f"{name}: missing or changed after the prediction was saved")
        return (pd.read_csv(d / "scores.csv", parse_dates=["time"]),
                pd.read_csv(d / "alerts.csv", parse_dates=["time"]))

    def list_predictions(self) -> list[PredictionRecord]:
        if not self.root.exists():
            return []
        out = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            out.append(self.read_prediction(d.name))  # an unexpected folder raises StoreError
        return out

    # ---- evaluations ----
    def save_evaluation(self, record: EvaluationRecord,
                        tables: dict[str, pd.DataFrame] | None = None) -> EvaluationRecord:
        pred = self.read_prediction(record.prediction_id)
        if pred.status != "completed":
            raise StoreError("only a completed prediction can be evaluated")
        eid = _check_id(record.evaluation_id)
        ed = self._dir(record.prediction_id) / "evaluations"
        path = ed / f"{eid}.json"
        if path.exists():
            raise FileExistsError(f"evaluation already exists: {eid}")
        tables = tables or {}
        for name in tables:
            if not _TABLE.match(name):
                raise StoreError(f"invalid table name: {name!r}")
        ed.mkdir(exist_ok=True)
        if tables:
            (ed / eid).mkdir(exist_ok=False)
            for name, df in tables.items():
                _write_csv(ed / eid / f"{name}.csv", df)
        saved = replace(record, tables=sorted(tables))
        _write_text(path, _dump(saved))  # manifest last
        return saved

    def read_evaluation(self, prediction_id: str, evaluation_id: str) -> EvaluationRecord:
        path = self._dir(prediction_id) / "evaluations" / f"{_check_id(evaluation_id)}.json"
        return _load(EvaluationRecord, path)

    def list_evaluations(self, prediction_id: str) -> list[EvaluationRecord]:
        ed = self._dir(prediction_id) / "evaluations"
        if not ed.exists():
            return []
        return [self.read_evaluation(prediction_id, p.stem) for p in sorted(ed.glob("*.json"))]

    def read_evaluation_table(self, prediction_id: str, evaluation_id: str,
                              name: str) -> pd.DataFrame:
        rec = self.read_evaluation(prediction_id, evaluation_id)
        if name not in rec.tables:
            raise StoreError(f"evaluation has no table '{name}'")
        return pd.read_csv(self._dir(prediction_id) / "evaluations" / evaluation_id
                           / f"{name}.csv")

    # ---- feedback decisions ----
    def save_feedback(self, record: FeedbackRecord) -> None:
        self.read_evaluation(record.prediction_id, record.evaluation_id)  # must exist
        fid = _check_id(record.feedback_id)
        fd = self._dir(record.prediction_id) / "feedback"
        path = fd / f"{fid}.json"
        if path.exists():
            raise FileExistsError(f"feedback already exists: {fid}")
        fd.mkdir(exist_ok=True)
        _write_text(path, _dump(record))

    def list_feedback(self, prediction_id: str) -> list[FeedbackRecord]:
        fd = self._dir(prediction_id) / "feedback"
        if not fd.exists():
            return []
        return [_load(FeedbackRecord, p) for p in sorted(fd.glob("*.json"))]

    def read_feedback(self, prediction_id: str, feedback_id: str) -> FeedbackRecord:
        path = self._dir(prediction_id) / "feedback" / f"{_check_id(feedback_id)}.json"
        return _load(FeedbackRecord, path)

    def link_feedback(self, prediction_id: str, feedback_id: str, run_id: str,
                      version: str) -> FeedbackRecord:
        """Set the learning run an accepted decision led to. One-way: only None -> value."""
        rec = self.read_feedback(prediction_id, feedback_id)
        if rec.decision != "accepted":
            raise StoreError("only an accepted decision can be linked to a learning run")
        if rec.resulting_run_id is not None:
            raise StoreError(f"already linked to run {rec.resulting_run_id}")
        linked = replace(rec, resulting_run_id=run_id, resulting_version=version)
        path = self._dir(prediction_id) / "feedback" / f"{_check_id(feedback_id)}.json"
        _write_text(path, _dump(linked))
        return linked