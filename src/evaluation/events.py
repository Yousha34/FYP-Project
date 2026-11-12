from __future__ import annotations

import numpy as np
import pandas as pd

NAN = float("nan")
Window = tuple[pd.Timestamp, pd.Timestamp]


def _metrics(n_windows, n_detected, n_alerts, n_true, days, delays) -> dict:
    n_false = n_alerts - n_true
    recall = n_detected / n_windows if n_windows else NAN
    precision = n_true / n_alerts if n_alerts else NAN
    if np.isnan(recall) or np.isnan(precision):
        f1 = NAN
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "n_windows": n_windows,
        "n_detected": n_detected,
        "n_alerts": n_alerts,
        "n_true_alerts": n_true,
        "n_false_alarms": n_false,
        "days": days,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_day": n_false / days if days > 0 else NAN,
        "delay_minutes": float(np.median(delays)) if len(delays) else NAN,
        "delays_minutes": list(delays),
    }


def evaluate_events(
    windows: list[Window], alert_times, period_start: pd.Timestamp, period_end: pd.Timestamp
) -> dict:
    """Window-based evaluation. Only alerts inside [period_start, period_end] count.
    Pass only windows fully inside the period (see split.windows_in_part).

    window detected      = at least one alert time inside the window (ends inclusive)
    recall               = detected windows / total windows
    precision            = alerts that fall inside some window / total alerts
    false alarms         = alerts outside every window
    false alarms per day = false alarms / days in the period
    detection delay      = first alert time in a detected window minus window start
                           (minutes; median over detected windows)
    f1                   = harmonic mean of precision and recall
    NaN (not 0) when undefined: no windows -> recall/f1 NaN; no alerts -> precision/f1 NaN;
    no detected window -> delay NaN. Counts are returned too, so results can be pooled
    with pool_events() (pooled metrics come from summed counts, never averaged ratios).
    """
    alerts = pd.DatetimeIndex(sorted(alert_times))
    if len(alerts):
        alerts = alerts[(alerts >= period_start) & (alerts <= period_end)]
    n_alerts = len(alerts)
    in_any = np.zeros(n_alerts, dtype=bool)
    delays, n_detected = [], 0
    if n_alerts:
        for start, end in windows:
            inside = np.asarray((alerts >= start) & (alerts <= end))
            in_any |= inside
            if inside.any():
                n_detected += 1
                delays.append((alerts[inside][0] - start) / pd.Timedelta(minutes=1))
    days = (period_end - period_start) / pd.Timedelta(days=1)
    return _metrics(len(windows), n_detected, n_alerts, int(in_any.sum()), days, delays)


def pool_events(results: list[dict]) -> dict:
    """Pool several evaluate_events() results (e.g. across series) from summed counts."""
    delays = [d for r in results for d in r["delays_minutes"]]
    return _metrics(
        sum(r["n_windows"] for r in results),
        sum(r["n_detected"] for r in results),
        sum(r["n_alerts"] for r in results),
        sum(r["n_true_alerts"] for r in results),
        sum(r["days"] for r in results),
        delays,
    )


def alert_summary(
    alert_times,
    scores: pd.Series,
    threshold: float,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> dict:
    """UNLABELLED mode: only what can be said without labels.

    Deliberately has NO precision/recall/f1/false-alarm keys (they would be meaningless).
    flagged_rate = share of scored rows above the threshold (NaN scores are not counted).
    """
    alerts = pd.DatetimeIndex(sorted(alert_times))
    if len(alerts):
        alerts = alerts[(alerts >= period_start) & (alerts <= period_end)]
    days = (period_end - period_start) / pd.Timedelta(days=1)
    n_scored = int(scores.notna().sum())
    n_flagged = int((scores > threshold).sum())
    return {
        "labelled": False,
        "n_alerts": len(alerts),
        "days": days,
        "alerts_per_day": len(alerts) / days if days > 0 else NAN,
        "n_scored": n_scored,
        "n_flagged": n_flagged,
        "flagged_rate": n_flagged / n_scored if n_scored else NAN,
    }

WINDOW_TABLE_COLUMNS = [
    "window_start", "window_end", "detected", "n_alerts", "first_alert", "delay_minutes",
]


def _alerts_in_period(alert_times, period_start, period_end) -> pd.DatetimeIndex:
    alerts = pd.DatetimeIndex(sorted(alert_times))
    if len(alerts):
        alerts = alerts[(alerts >= period_start) & (alerts <= period_end)]
    return alerts


def window_table(
    windows: list[Window], alert_times, period_start: pd.Timestamp, period_end: pd.Timestamp
) -> pd.DataFrame:
    """One row per real window: caught or missed. Same rules as evaluate_events().

    detected = at least one alert inside the window (ends inclusive); n_alerts = alerts inside;
    first_alert / delay_minutes (first alert minus window start) are NaT / NaN when missed.
    """
    alerts = _alerts_in_period(alert_times, period_start, period_end)
    rows = []
    for start, end in windows:
        inside = alerts[(alerts >= start) & (alerts <= end)] if len(alerts) else alerts
        found = len(inside) > 0
        first = inside[0] if found else pd.NaT
        rows.append({
            "window_start": start,
            "window_end": end,
            "detected": found,
            "n_alerts": len(inside),
            "first_alert": first,
            "delay_minutes": (first - start) / pd.Timedelta(minutes=1) if found else NAN,
        })
    return pd.DataFrame(rows, columns=WINDOW_TABLE_COLUMNS)


def classify_alerts(
    windows: list[Window], alerts: pd.DataFrame, period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> pd.DataFrame:
    """Alerts inside the period with a 'kind' column: 'true' (inside a window) or 'false'."""
    if alerts.empty:
        return alerts.assign(kind=pd.Series(dtype=object))
    t = pd.DatetimeIndex(alerts["time"])
    keep = np.asarray((t >= period_start) & (t <= period_end))
    out = alerts[keep].reset_index(drop=True)
    t = pd.DatetimeIndex(out["time"])
    in_window = np.zeros(len(out), dtype=bool)
    for start, end in windows:
        in_window |= np.asarray((t >= start) & (t <= end))
    out["kind"] = np.where(in_window, "true", "false")
    return out


def false_alarm_list(
    windows: list[Window], alerts: pd.DataFrame, period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> pd.DataFrame:
    """Only the alerts outside every window (these are the false alarms)."""
    out = classify_alerts(windows, alerts, period_start, period_end)
    return out[out["kind"] == "false"].reset_index(drop=True)


def drop_alerts_in_windows(alerts: pd.DataFrame, windows: list[Window]):
    """(kept, dropped). Alerts whose time lies inside any of `windows` (ends inclusive).
    Used for windows excluded from evaluation (they crossed a split edge): an alert inside an
    excluded window is neither a true alert nor a false alarm, so it is left out of the metrics."""
    if alerts.empty or not windows:
        return alerts.reset_index(drop=True), alerts.iloc[0:0].reset_index(drop=True)
    t = pd.DatetimeIndex(alerts["time"])
    hit = np.zeros(len(t), dtype=bool)
    for start, end in windows:
        hit |= np.asarray((t >= start) & (t <= end))
    return alerts[~hit].reset_index(drop=True), alerts[hit].reset_index(drop=True)