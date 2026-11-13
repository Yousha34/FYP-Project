from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import feature_columns
from src.experiments.gen_policies import CAL_FRAC, FIT_FRAC, _prepare, _score, fit_adapt
from src.predictions.store import ALERT_COLUMNS, PredictionStore
from src.predictions.strategy import (
    Strategy,
    recipe_hash,
    series_meta,
    validate_strategy_for_series,
    warning,
)
from src.predictions.types import PredictionRecord, new_id, now_iso
from src.scoring.alerts import build_alerts

REGION_NOTE = ("Predictions cover only the last 55% of the series: the first 45% was used to "
               "fit the model and to set the threshold.")


class IncompatibleSeries(Exception):
    """The strategy cannot run on this series. No prediction record is created."""


def _compatibility(strategy: Strategy, csv_path: Path) -> list[str]:
    problems = validate_strategy_for_series(strategy, series_meta(csv_path))
    if strategy.execution_policy != "adapt":
        problems.append(f"execution policy '{strategy.execution_policy}' is not supported here")
    expected = {"fit": FIT_FRAC, "cal": CAL_FRAC, "eval_from": FIT_FRAC + CAL_FRAC}
    lay = strategy.layout
    if any(abs(lay.get(k, -1.0) - v) > 1e-9 for k, v in expected.items()):
        problems.append(f"layout {lay} differs from the evaluated layout {expected}")
    return problems


def predict_series(root: str | Path, key: str, strategy: Strategy, *, store: PredictionStore,
                   dataset_id: str = "nab") -> PredictionRecord:
    """Run `strategy` on <root>/data/<key> and save the result as a prediction.

    Reads values and timestamps only: no labels, no label files. Returns the saved record;
    check `.status` ('completed' or 'failed')."""
    csv_path = Path(root) / "data" / key
    problems = _compatibility(strategy, csv_path)
    if problems:
        raise IncompatibleSeries("; ".join(problems))

    record = PredictionRecord(
        prediction_id=new_id("pred"), dataset_id=dataset_id, series_key=key,
        input_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        strategy_id=strategy.strategy_id, strategy_version=strategy.version,
        strategy_hash=recipe_hash(strategy), execution_policy=strategy.execution_policy,
        created_at=now_iso())
    store.create_prediction(record)
    try:
        model = strategy.detector["model"]
        df, feats = _prepare(root, key)
        if list(feats.columns) != feature_columns(strategy.feature_cfg):
            raise ValueError("feature columns differ from the strategy's feature config")
        det, thr, eval_df = fit_adapt(df, feats, model, strategy.detector.get("params", {}),
                                      strategy.percentile)
        if not np.isfinite(thr):
            raise ValueError("threshold could not be calibrated (no finite scores)")
        scores = _score(det, model, df, feats, eval_df)
        ap = strategy.alert_policy
        al = build_alerts(scores, thr, ap["k"], ap["n"],
                          pd.Timedelta(minutes=ap["cooldown_minutes"]))
        alerts = al.reindex(columns=ALERT_COLUMNS)
        score_tbl = pd.DataFrame({
            "time": scores.index, "score": scores.to_numpy(), "threshold": float(thr),
            "flagged": (scores.to_numpy() > thr)})  # NaN > thr is False
        days = (eval_df.index[-1] - eval_df.index[0]) / pd.Timedelta(days=1)
        details = {
            "threshold": float(thr), "percentile": strategy.percentile,
            "model": model, "n_rows_total": len(df), "n_eval_rows": len(eval_df),
            "eval_start": str(eval_df.index[0]), "eval_end": str(eval_df.index[-1]),
            "n_nan_scores": int(scores.isna().sum()), "n_alerts": len(alerts),
            "alerts_per_day": (len(alerts) / days) if days > 0 else 0.0,
            "strategy_status": strategy.status, "warning": warning(strategy),
            "region_note": REGION_NOTE}
        return store.complete_prediction(record.prediction_id, score_tbl, alerts, details)
    except Exception as e:  # noqa: BLE001 - recorded as a failed prediction, never hidden
        return store.fail_prediction(record.prediction_id, f"{type(e).__name__}: {e}")