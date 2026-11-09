import numpy as np
import pandas as pd
import pytest

from src.scoring.alerts import (
    build_alerts,
    cooldown,
    flags_from_scores,
    persistence,
    severity,
)

T0 = pd.Timestamp("2014-01-01", tz="UTC")


def _idx(n):
    return pd.date_range(T0, periods=n, freq="5min")


def _t(m):
    return T0 + pd.Timedelta(minutes=m)


def test_flags_nan_false_and_strict_greater():
    s = pd.Series([1.0, 2.0, 3.0, np.nan], index=_idx(4))
    assert flags_from_scores(s, 2.0).tolist() == [False, False, True, False]


def test_persistence_boundaries():
    f = pd.Series([1, 1, 0, 1, 0, 0, 0], index=_idx(7)).astype(bool)
    assert persistence(f, 3, 5).tolist() == [False, False, False, True, True, False, False]
    f2 = pd.Series([1, 1, 0, 0, 0], index=_idx(5)).astype(bool)
    assert not persistence(f2, 3, 5).any()
    assert persistence(pd.Series([True] * 3, index=_idx(3)), 3, 3).tolist() == [False, False, True]
    with pytest.raises(ValueError):
        persistence(f, 6, 5)


def test_cooldown_drops_close_keeps_exact():
    times = [_t(0), _t(5), _t(10), _t(15), _t(20), _t(30)]
    assert cooldown(times, pd.Timedelta(minutes=15)) == [_t(0), _t(15), _t(30)]
    assert cooldown([], pd.Timedelta(minutes=15)) == []


def test_severity_levels_and_boundaries():
    assert severity(0, 1.0) == "Low"
    assert severity(5, 1.0) == "Medium"
    assert severity(14.9, 1.0) == "Medium"
    assert severity(15, 1.0) == "High"
    assert severity(0, 1.6) == "High"
    assert severity(0, 1.5) == "Low"  # strictly greater than 1.5


def test_build_alerts_escalates_during_sustained_anomaly():
    s = pd.Series(0.0, index=_idx(50))
    s.iloc[10:41] = 1.2  # threshold 1.0 -> ratio 1.2 (not > 1.5)
    a = build_alerts(s, 1.0, k=3, n=5, cool=pd.Timedelta(minutes=5))
    assert a["time"].iloc[0] == _idx(50)[12]  # third abnormal reading
    assert a["severity"].tolist()[:4] == ["Low", "Medium", "Medium", "High"]
    assert list(a.columns) == ["time", "score", "severity"]


def test_build_alerts_default_cooldown_spacing():
    s = pd.Series(0.0, index=_idx(50))
    s.iloc[10:41] = 2.0
    a = build_alerts(s, 1.0)  # k=3, n=5, cooldown 15 min
    assert (a["time"].diff().dropna() >= pd.Timedelta(minutes=15)).all()
    assert (a["severity"] == "High").all()  # ratio 2.0 > 1.5


def test_isolated_spikes_no_alert_and_empty_frame():
    s = pd.Series(0.0, index=_idx(30))
    s.iloc[[5, 15, 25]] = 5.0
    a = build_alerts(s, 1.0)
    assert a.empty and list(a.columns) == ["time", "score", "severity"]


def test_nan_score_row_never_alerts():
    s = pd.Series(0.0, index=_idx(20))
    s.iloc[10:13] = 2.0
    s.iloc[13] = np.nan  # gap row right after 3 abnormal readings
    a = build_alerts(s, 1.0, cool=pd.Timedelta(minutes=1))
    assert _idx(20)[13] not in set(a["time"])
    assert _idx(20)[12] in set(a["time"])