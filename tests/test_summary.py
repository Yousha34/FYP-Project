import numpy as np
import pandas as pd

from src.evaluation.events import alert_summary, evaluate_events
from src.evaluation.summary import data_summary, summarize_many, summarize_run

T = pd.Timestamp("2014-01-01", tz="UTC")


def _t(minutes):
    return T + pd.Timedelta(minutes=minutes)


WINDOWS = [(_t(60), _t(120)), (_t(180), _t(240)), (_t(300), _t(360))]
START, END = _t(0), _t(500)


def _labelled(windows=WINDOWS, alerts=(70, 90, 150, 360)):
    m = evaluate_events(windows, [_t(a) for a in alerts], START, END)
    return {"series": "s", "model": "m", "part": "val", "labelled": True, "metrics": m}


def _unlabelled():
    idx = pd.date_range(T, periods=10, freq="1D")
    scores = pd.Series([np.nan, 1, 5, 6, 1, 1, 7, 1, 1, 1], index=idx)
    m = alert_summary([idx[2], idx[6]], scores, 4.0, idx[0], idx[8])
    return {"series": "u", "model": "m", "part": "val", "labelled": False, "metrics": m}


def test_summarize_run_labelled():
    s = summarize_run(_labelled())
    assert (s["n_windows"], s["caught"], s["missed"], s["false_alarms"]) == (3, 2, 1, 1)
    assert s["headline"] == "3 real windows: caught 2, missed 1; 1 false alarms"


def test_summarize_run_labelled_zero_windows():
    s = summarize_run(_labelled(windows=[], alerts=(70, 90)))
    assert s["n_windows"] == 0 and s["false_alarms"] == 2
    assert "no anomaly windows" in s["headline"]


def test_summarize_run_unlabelled_has_no_accuracy():
    s = summarize_run(_unlabelled())
    assert s["labelled"] is False and s["headline"].startswith("No labels")
    for banned in ("f1", "precision", "recall", "false_alarms_per_day"):
        assert banned not in s
    assert s["n_windows"] is None and s["caught"] is None and s["false_alarms"] is None


def test_summarize_many_pools_only_labelled():
    a, b = _labelled(), _labelled(windows=WINDOWS[:1], alerts=(70,))
    s = summarize_many([a, b, _unlabelled()])
    assert (s["n_series"], s["n_labelled"], s["n_unlabelled"]) == (3, 2, 1)
    assert s["pooled"]["n_windows"] == 4 and s["pooled"]["n_detected"] == 3
    none = summarize_many([_unlabelled()])
    assert none["pooled"] is None and none["n_unlabelled"] == 1


def test_data_summary_parts_and_boundary():
    idx = pd.date_range(T, periods=1000, freq="5min")
    df = pd.DataFrame({"value": 1.0, "interpolated": False, "gap": False}, index=idx)
    df.loc[idx[[5, 6, 7]], "gap"] = True
    windows = [(idx[700], idx[710]), (idx[590], idx[610])]  # inside val; crosses train|val
    s = data_summary(df, windows, labelled=True)
    assert s["rows"] == 1000 and s["step_minutes"] == 5 and s["gap_rows"] == 3
    assert [s["parts"][p]["rows"] for p in ("train", "val", "test")] == [600, 200, 200]
    assert s["parts"]["val"]["n_windows"] == 1 and s["parts"]["val"]["n_boundary"] == 1
    assert s["parts"]["train"]["n_windows"] == 0 and s["parts"]["train"]["n_boundary"] == 1
    assert s["parts"]["test"]["n_windows"] == 0 and s["n_windows_total"] == 2
    assert data_summary(df, [], labelled=False)["n_windows_total"] is None