from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.datasets.labels import labels_for_series
from src.evaluation.events import alert_summary, drop_alerts_in_windows, evaluate_events
from src.features.build import build_features
from src.loaders.nab_loader import load_series
from src.models.iforest import IForestDetector
from src.models.lof import LOFDetector
from src.models.ocsvm import OCSVMDetector
from src.models.zscore import ZScoreDetector
from src.preprocessing.clean import regularize
from src.preprocessing.split import (
    drop_anomaly_rows,
    normal_mask,
    split_windows,
    time_split,
)
from src.scoring.alerts import DEFAULT_COOLDOWN, build_alerts
from src.scoring.threshold import calibrate_threshold

log = logging.getLogger(__name__)

NAB_ROOT = Path("data/raw/NAB")
DETECTORS = {
    "zscore": ZScoreDetector,
    "iforest": IForestDetector,
    "lof": LOFDetector,
    "ocsvm": OCSVMDetector,
}


def run_one(
    key: str,
    model: str,
    params: dict | None = None,
    root: str | Path = NAB_ROOT,
    eval_on: str = "val",
    final: bool = False,
    pct: float = 99.0,
    k: int = 3,
    n: int = 5,
    cool: pd.Timedelta = DEFAULT_COOLDOWN,
) -> dict:
    """One series, one model, end to end. Evaluates on 'val' (default) or 'test'.

    Test is only allowed with final=True (single final run). The threshold is ALWAYS
    calibrated on normal validation rows; the scaler/model are fitted on train only
    (anomaly-window rows removed from train). Rows without a score (warm-up, gaps) never alert.

    Labels are optional. If the series key is in <root>/labels/combined_windows.json it is
    LABELLED (an empty list = zero anomalies) and metrics come from evaluate_events().
    Otherwise it is UNLABELLED: nothing is removed from train, the threshold uses all
    validation rows, and metrics come from alert_summary() (no precision/recall/F1).
    The result has 'labelled' and 'windows' (the windows used for evaluation).
    """
    if eval_on not in ("val", "test"):
        raise ValueError("eval_on must be 'val' or 'test'")
    if eval_on == "test" and not final:
        raise PermissionError("test set is only evaluated in the final run (final=True)")
    if model not in DETECTORS:
        raise KeyError(f"unknown model '{model}', choose from {sorted(DETECTORS)}")

    root = Path(root)
    df = regularize(load_series(root / "data" / key))
    windows, labelled = labels_for_series(root / "labels" / "combined_windows.json", key)
    feats = build_features(df)

    _, val_df, test_df = time_split(df)
    feats_train = feats[feats.index < val_df.index[0]]
    n_train_before = len(feats_train)
    feats_train = drop_anomaly_rows(feats_train, windows)
    det = DETECTORS[model](**(params or {})).fit(feats_train)

    def score_part(part_df: pd.DataFrame) -> pd.Series:
        if model == "zscore":  # needs the full regular grid (gaps stay NaN), past-only
            return pd.Series(det.score(df), index=df.index).loc[part_df.index]
        fp = feats[(feats.index >= part_df.index[0]) & (feats.index <= part_df.index[-1])]
        if fp.empty:
            return pd.Series(float("nan"), index=part_df.index)
        return pd.Series(det.score(fp), index=fp.index).reindex(part_df.index)

    val_scores = score_part(val_df)
    thr = calibrate_threshold(
        val_scores.to_numpy(), normal_mask(val_df, windows).to_numpy(), pct
    )

    part_df = val_df if eval_on == "val" else test_df
    scores = val_scores if eval_on == "val" else score_part(test_df)
    alerts = build_alerts(scores, thr, k, n, cool)
    inside, boundary = split_windows(windows, part_df)
    # alerts inside windows that were excluded (crossed a split edge) are not evaluated
    alerts, alerts_excluded = drop_alerts_in_windows(alerts, boundary)
    start, end = part_df.index[0], part_df.index[-1]
    if labelled:
        metrics = evaluate_events(inside, alerts["time"], start, end)
    else:
        metrics = alert_summary(alerts["time"], scores, thr, start, end)

    return {
        "series": key,
        "model": model,
        "part": eval_on,
        "labelled": labelled,
        "windows": inside,
        "threshold": thr,
        "n_boundary": len(boundary),
        "n_train_rows": len(feats_train),
        "n_train_anomaly_dropped": n_train_before - len(feats_train),
        "metrics": metrics,
        "alerts": alerts,
        "alerts_excluded": alerts_excluded,
        "scores": scores,
    }