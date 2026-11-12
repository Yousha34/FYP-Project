from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src.predictions.evaluation import labels_fingerprint
from src.predictions.store import PredictionStore
from src.predictions.strategy import Strategy, series_meta, validate_strategy_for_series

# An untuned UI hint, not a metric: above this many alerts per day the output is probably noise.
ALERT_STORM_PER_DAY = 20.0


def list_series(root: str | Path) -> list[str]:
    """Series keys under <root>/data (files only; labels are never touched)."""
    base = Path(root) / "data"
    if not base.is_dir():
        return []
    return sorted(p.relative_to(base).as_posix() for p in base.rglob("*.csv") if p.is_file())


def strategy_label(s: Strategy) -> str:
    return f"{s.strategy_id} v{s.version}"


def compatibility(root: str | Path, key: str, strategies: list[Strategy]) -> dict[str, list[str]]:
    """strategy label -> reasons it cannot run on this series (empty list = compatible)."""
    try:
        meta = series_meta(Path(root) / "data" / key)
    except Exception as e:  # noqa: BLE001 - shown to the user as the reason
        why = [f"series could not be read: {type(e).__name__}: {e}"]
        return {strategy_label(s): why for s in strategies}
    return {strategy_label(s): validate_strategy_for_series(s, meta) for s in strategies}


def storm_warning(details: dict) -> str | None:
    per_day = details.get("alerts_per_day")
    if per_day is not None and per_day > ALERT_STORM_PER_DAY:
        return (f"{per_day:.1f} alerts per day: this is a lot. Many alerts at this rate are "
                "usually noise, so treat this prediction with care.")
    return None


def history_table(store: PredictionStore) -> pd.DataFrame:
    rows = []
    for r in store.list_predictions():
        rows.append({
            "prediction_id": r.prediction_id, "created_at": r.created_at, "series": r.series_key,
            "strategy": f"{r.strategy_id} v{r.strategy_version}", "status": r.status,
            "n_alerts": r.details.get("n_alerts"),
            "alerts_per_day": r.details.get("alerts_per_day"),
            "evaluations": len(store.list_evaluations(r.prediction_id))})
    cols = ["prediction_id", "created_at", "series", "strategy", "status", "n_alerts",
            "alerts_per_day", "evaluations"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("created_at", ascending=False, ignore_index=True)


def prediction_figure(scores: pd.DataFrame, alerts: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=scores["time"], y=scores["score"], mode="lines", name="score"))
    if len(scores):
        fig.add_trace(go.Scatter(x=scores["time"], y=scores["threshold"], mode="lines",
                                 name="threshold", line={"dash": "dash"}))
    if len(alerts):
        y = scores.set_index("time")["score"].reindex(alerts["time"])
        fig.add_trace(go.Scatter(x=alerts["time"], y=y.to_numpy(), mode="markers", name="alert",
                                 marker={"size": 9, "symbol": "x"}))
    fig.update_layout(height=320, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      title="Anomaly score, threshold and alerts (no labels shown)")
    return fig

def _fmt(v, nd: int = 3) -> str:
    if v is None:
        return "undefined"  # never shown as 0: it was not measured
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def evaluation_kind(ev) -> str:
    """unlabelled | labelled_empty | labelled_none_in_period | labelled"""
    if not ev.labelled:
        return "unlabelled"
    if ev.metrics.get("n_windows") == 0:
        return "labelled_empty" if ev.labels_sha256 == labels_fingerprint([]) \
            else "labelled_none_in_period"
    return "labelled"


def metric_rows(ev) -> pd.DataFrame:
    m = ev.metrics
    if not ev.labelled:  # detector output only: no accuracy of any kind
        rows = [("alerts", "n_alerts"), ("alerts per day", "alerts_per_day"),
                ("scored points", "n_scored"), ("points above threshold", "n_flagged"),
                ("share of points above threshold", "flagged_rate")]
    else:
        rows = [("real windows evaluated", "n_windows"), ("windows detected", "n_detected"),
                ("recall", "recall"), ("precision", "precision"), ("F1", "f1"),
                ("alerts", "n_alerts"), ("alerts inside a real window", "n_true_alerts"),
                ("false alarms", "n_false_alarms"),
                ("false alarms per day", "false_alarms_per_day"),
                ("mean detection delay (min)", "delay_minutes"),
                ("windows crossing the period edge (not evaluated)", "n_boundary"),
                ("windows outside the scored period", "n_windows_outside"),
                ("alerts dropped inside edge windows", "n_alerts_excluded")]
    return pd.DataFrame({"measure": [r[0] for r in rows],
                         "value": [_fmt(m.get(r[1])) for r in rows]})


def provenance_rows(ev, pred) -> pd.DataFrame:
    items = {
        "evaluation id": ev.evaluation_id, "prediction id": pred.prediction_id,
        "label source": ev.label_source, "labels sha256": ev.labels_sha256 or "(no labels)",
        "evaluated at": ev.evaluated_at,
        "strategy": f"{pred.strategy_id} v{pred.strategy_version}",
        "strategy hash": pred.strategy_hash, "prediction input sha256": pred.input_sha256}
    return pd.DataFrame({"field": list(items), "value": [str(v) for v in items.values()]})