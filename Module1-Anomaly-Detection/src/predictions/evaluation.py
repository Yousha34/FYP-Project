from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from src.datasets.labels import labels_for_series
from src.evaluation.events import (
    alert_summary,
    drop_alerts_in_windows,
    evaluate_events,
    false_alarm_list,
    window_table,
)
from src.predictions.store import PredictionStore, StoreError
from src.predictions.types import EvaluationRecord, new_id, now_iso
from src.preprocessing.split import split_windows

NAB_LABELS = "nab_combined_windows"
METRIC_KEYS = ("n_windows", "n_detected", "n_alerts", "n_true_alerts", "n_false_alarms", "days",
               "precision", "recall", "f1", "false_alarms_per_day", "delay_minutes",
               "delays_minutes")


def _normalize(labels) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Validated, UTC, sorted windows. Naive timestamps are refused (no guessing a timezone)."""
    out = []
    for i, w in enumerate(labels):
        try:
            s, e = w
        except (TypeError, ValueError):
            raise ValueError(f"window {i} must be a (start, end) pair") from None
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        if s.tzinfo is None or e.tzinfo is None:
            raise ValueError(f"window {i} has no timezone: labels must be timezone-aware")
        s, e = s.tz_convert("UTC"), e.tz_convert("UTC")
        if s > e:
            raise ValueError(f"window {i} starts after it ends")
        out.append((s, e))
    return sorted(out)


def labels_fingerprint(windows) -> str:
    canon = json.dumps([[s.isoformat(), e.isoformat()] for s, e in windows])
    return hashlib.sha256(canon.encode()).hexdigest()


def _clean(v):
    """NaN -> None so the saved JSON is valid."""
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def evaluate_prediction(prediction_id: str, labels, *, label_source: str,
                        store: PredictionStore) -> EvaluationRecord:
    """Compare the SAVED alerts of a completed prediction with ground truth.

    labels=None -> no labels exist (unlabelled evaluation, label_source must be 'none').
    labels=[...] -> labelled; an empty list means 'labelled, zero anomalies'.
    The same prediction and the same labels return the existing evaluation; changed labels
    create a new one. Never reruns a model and never touches the prediction's files."""
    if labels is None:
        if label_source != "none":
            raise ValueError("without labels, label_source must be 'none'")
        windows, sha = None, None
    else:
        if not label_source or label_source == "none":
            raise ValueError("labelled evaluation needs a real label_source (not 'none')")
        windows = _normalize(labels)
        sha = labels_fingerprint(windows)

    pred = store.read_prediction(prediction_id)
    if pred.status != "completed":
        raise StoreError(f"prediction is '{pred.status}': only a completed prediction can be "
                         "evaluated")
    for existing in store.list_evaluations(prediction_id):
        if existing.labels_sha256 == sha and existing.labelled == (windows is not None):
            return existing  # idempotent: same prediction + same labels

    scores, alerts = store.read_outputs(prediction_id)  # hash-verified saved outputs
    if scores.empty:
        raise StoreError("the prediction has no scored rows")
    start, end = scores["time"].iloc[0], scores["time"].iloc[-1]

    tables: dict[str, pd.DataFrame] = {}
    if windows is None:
        threshold = float(scores["threshold"].iloc[0])
        metrics = alert_summary(alerts["time"], scores.set_index("time")["score"], threshold,
                                start, end)
    else:
        # a column is needed: an index-only frame counts as empty in split_windows
        period = pd.DataFrame({"x": 0}, index=pd.DatetimeIndex(scores["time"]))
        inside, boundary = split_windows(windows, period)
        kept, dropped = drop_alerts_in_windows(alerts, boundary)
        m = evaluate_events(inside, kept["time"], start, end)
        metrics = {k: m[k] for k in METRIC_KEYS}
        metrics.update({"n_boundary": len(boundary), "n_alerts_excluded": len(dropped),
                        "n_windows_outside": len(windows) - len(inside) - len(boundary)})
        tables = {"window_table": window_table(inside, kept["time"], start, end),
                  "false_alarms": false_alarm_list(inside, kept, start, end)}

    record = EvaluationRecord(
        evaluation_id=new_id("eval"), prediction_id=prediction_id,
        label_source=label_source, labels_sha256=sha, labelled=windows is not None,
        evaluated_at=now_iso(), metrics=_clean(metrics))
    return store.save_evaluation(record, tables)


def evaluate_from_nab(prediction_id: str, root: str | Path, *,
                      store: PredictionStore) -> EvaluationRecord:
    """Attach the NAB-layout labels of the prediction's series. This is the first (and only)
    place labels are read, and it runs after the prediction has been saved."""
    pred = store.read_prediction(prediction_id)
    windows, labelled = labels_for_series(Path(root) / "labels" / "combined_windows.json",
                                          pred.series_key)
    if labelled:
        return evaluate_prediction(prediction_id, windows, label_source=NAB_LABELS, store=store)
    return evaluate_prediction(prediction_id, None, label_source="none", store=store)

def labels_hash(labels) -> str:
    """Fingerprint of a list of windows, exactly as evaluate_prediction computes it."""
    return labels_fingerprint(_normalize(labels))