from __future__ import annotations

import pandas as pd

ALERT_COLUMNS = ["time", "score", "severity"]
DEFAULT_COOLDOWN = pd.Timedelta(minutes=15)


def flags_from_scores(scores: pd.Series, threshold: float) -> pd.Series:
    """True where score > threshold. NaN score (warm-up, gap) -> False (never an alert)."""
    return (scores > threshold).fillna(False).astype(bool)


def persistence(flags: pd.Series, k: int = 3, n: int = 5) -> pd.Series:
    """True when at least k of the last n readings (current included) are abnormal."""
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n")
    return flags.astype(int).rolling(n, min_periods=1).sum() >= k


def cooldown(trigger_times, cooldown: pd.Timedelta) -> list[pd.Timestamp]:
    """Drop alerts that come within `cooldown` of the previous KEPT alert.
    An alert exactly `cooldown` after the previous kept one is kept."""
    kept: list[pd.Timestamp] = []
    for t in sorted(trigger_times):
        if not kept or t - kept[-1] >= cooldown:
            kept.append(t)
    return kept


def severity(
    duration_minutes: float,
    score_ratio: float,
    medium_min: float = 5,
    high_min: float = 15,
    high_ratio: float = 1.5,
) -> str:
    """'Low' | 'Medium' | 'High' (single-metric rules; starting values).
    High: sustained >= high_min minutes OR score_ratio > high_ratio.
    Medium: sustained >= medium_min minutes. Otherwise Low."""
    if duration_minutes >= high_min or score_ratio > high_ratio:
        return "High"
    if duration_minutes >= medium_min:
        return "Medium"
    return "Low"


def build_alerts(
    scores: pd.Series,
    threshold: float,
    k: int = 3,
    n: int = 5,
    cool: pd.Timedelta = DEFAULT_COOLDOWN,
) -> pd.DataFrame:
    """scores -> flags -> persistence -> cooldown -> severity. Returns columns time, score, severity.

    - Only rows with a valid (non-NaN) score can trigger, so gap rows never alert.
    - duration = minutes since the current persistent episode started (first persistent row),
      so a fresh alert is 'Low' and escalates while the abnormal state continues.
    - score_ratio = max score over the last n readings / threshold.
    """
    flags = flags_from_scores(scores, threshold)
    pers = persistence(flags, k, n) & scores.notna()
    kept = cooldown(list(pers.index[pers]), cool)

    run_id = (pers != pers.shift()).cumsum()
    run_start = pers.index.to_series().groupby(run_id).transform("min")
    recent_max = scores.rolling(n, min_periods=1).max()

    rows = []
    for t in kept:
        duration = (t - run_start[t]).total_seconds() / 60
        ratio = float(recent_max[t] / threshold)
        rows.append((t, float(scores[t]), severity(duration, ratio)))
    return pd.DataFrame(rows, columns=ALERT_COLUMNS)