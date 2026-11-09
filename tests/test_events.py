import pandas as pd
import pytest

from src.evaluation.events import evaluate_events, pool_events

T0 = pd.Timestamp("2014-01-01", tz="UTC")
END = T0 + pd.Timedelta(days=1)


def t(i):
    return T0 + pd.Timedelta(minutes=5 * i)


W1, W2 = (t(10), t(20)), (t(50), t(60))


def test_all_alerts_in_windows():
    r = evaluate_events([W1, W2], [t(12), t(55)], T0, END)
    assert (r["recall"], r["precision"], r["f1"]) == (1.0, 1.0, 1.0)
    assert r["n_false_alarms"] == 0
    assert r["delay_minutes"] == 17.5  # median of 10 and 25


def test_no_alerts():
    r = evaluate_events([W1, W2], [], T0, END)
    assert r["recall"] == 0.0 and r["n_false_alarms"] == 0
    assert pd.isna(r["precision"]) and pd.isna(r["f1"]) and pd.isna(r["delay_minutes"])


def test_only_false_alarms():
    r = evaluate_events([W1, W2], [t(30), t(40)], T0, END)
    assert r["recall"] == 0.0 and r["precision"] == 0.0 and r["f1"] == 0.0
    assert r["n_false_alarms"] == 2 and r["false_alarms_per_day"] == 2.0
    assert pd.isna(r["delay_minutes"])


def test_one_window_two_alerts():
    r = evaluate_events([W1, W2], [t(12), t(15)], T0, END)
    assert r["recall"] == 0.5 and r["precision"] == 1.0
    assert r["f1"] == pytest.approx(2 / 3)
    assert r["delay_minutes"] == 10.0  # first alert only


def test_no_windows():
    r = evaluate_events([], [t(5)], T0, END)
    assert pd.isna(r["recall"]) and pd.isna(r["f1"]) and r["precision"] == 0.0


def test_alert_at_window_start_and_outside_period_ignored():
    r = evaluate_events([W1], [t(10), END + pd.Timedelta(hours=1)], T0, END)
    assert r["delay_minutes"] == 0.0 and r["n_alerts"] == 1


def test_pool_uses_summed_counts():
    a = evaluate_events([W1, W2], [t(12), t(55)], T0, END)
    b = evaluate_events([W1], [t(30)], T0, END)
    p = pool_events([a, b])
    assert p["n_windows"] == 3 and p["n_detected"] == 2
    assert p["recall"] == pytest.approx(2 / 3) and p["precision"] == pytest.approx(2 / 3)
    assert p["false_alarms_per_day"] == 0.5  # 1 false alarm / 2 days
    assert p["delay_minutes"] == 17.5