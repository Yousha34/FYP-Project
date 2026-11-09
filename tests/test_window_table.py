import numpy as np
import pandas as pd

from src.evaluation.events import (
    WINDOW_TABLE_COLUMNS,
    classify_alerts,
    evaluate_events,
    false_alarm_list,
    window_table,
)

T = pd.Timestamp("2014-01-01", tz="UTC")


def _t(minutes):
    return T + pd.Timedelta(minutes=minutes)


WINDOWS = [(_t(60), _t(120)), (_t(180), _t(240)), (_t(300), _t(360))]
START, END = _t(0), _t(500)
ALERT_MIN = [70, 90, 150, 360, 1000]  # 360 = end of window 3 (inclusive); 1000 outside period


def _alerts():
    return pd.DataFrame({"time": [_t(m) for m in ALERT_MIN], "score": [1.0] * 5,
                         "severity": ["Low"] * 5})


def test_window_table_rows_and_consistency_with_evaluate_events():
    wt = window_table(WINDOWS, _alerts()["time"], START, END)
    assert list(wt.columns) == WINDOW_TABLE_COLUMNS
    assert wt["detected"].tolist() == [True, False, True]
    assert wt["n_alerts"].tolist() == [2, 0, 1]
    assert wt.loc[0, "first_alert"] == _t(70) and wt.loc[0, "delay_minutes"] == 10
    assert pd.isna(wt.loc[1, "first_alert"]) and np.isnan(wt.loc[1, "delay_minutes"])
    assert wt.loc[2, "delay_minutes"] == 60  # alert exactly on the window end counts

    m = evaluate_events(WINDOWS, _alerts()["time"], START, END)
    assert int(wt["detected"].sum()) == m["n_detected"] == 2
    assert float(np.median(wt["delay_minutes"].dropna())) == m["delay_minutes"] == 35


def test_window_table_empty_cases():
    empty = window_table([], _alerts()["time"], START, END)
    assert empty.empty and list(empty.columns) == WINDOW_TABLE_COLUMNS
    none = window_table(WINDOWS, [], START, END)
    assert not none["detected"].any() and none["n_alerts"].sum() == 0
    assert none["first_alert"].isna().all()


def test_classify_and_false_alarm_list_match_evaluate_events():
    c = classify_alerts(WINDOWS, _alerts(), START, END)
    assert len(c) == 4  # the alert at minute 1000 is outside the period
    assert c["kind"].tolist() == ["true", "true", "false", "true"]
    fa = false_alarm_list(WINDOWS, _alerts(), START, END)
    assert fa["time"].tolist() == [_t(150)]
    m = evaluate_events(WINDOWS, _alerts()["time"], START, END)
    assert len(fa) == m["n_false_alarms"] and (c["kind"] == "true").sum() == m["n_true_alerts"]


def test_classify_empty_alerts_keeps_columns():
    empty = pd.DataFrame(columns=["time", "score", "severity"])
    c = classify_alerts(WINDOWS, empty, START, END)
    assert c.empty and "kind" in c.columns
    assert false_alarm_list(WINDOWS, empty, START, END).empty