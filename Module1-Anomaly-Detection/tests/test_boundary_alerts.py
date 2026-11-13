import json

import numpy as np
import pandas as pd

from src.evaluation.events import drop_alerts_in_windows, evaluate_events
from src.learning.rounds import ALERTS, eval_on_chunk, prepare_series
from src.pipeline import run_one
from src.preprocessing.split import split_windows, windows_in_part

T0 = pd.Timestamp("2014-01-01", tz="UTC")
KEY = "syn/x.csv"


def _alerts(times):
    return pd.DataFrame({"time": times, "score": 1.0, "severity": "Low"})


def test_empty_part_returns_nothing_instead_of_indexerror():
    empty = pd.DataFrame({"value": []}, index=pd.DatetimeIndex([], tz="UTC"))
    w = [(T0, T0 + pd.Timedelta(hours=1))]
    assert split_windows(w, empty) == ([], [])
    assert windows_in_part(w, empty) == ([], 0)


def test_split_windows_separates_inside_boundary_and_outside():
    idx = pd.date_range(T0, periods=100, freq="5min")
    part = pd.DataFrame({"value": 0.0}, index=idx)
    inside_w = (idx[10], idx[20])
    crossing = (idx[90], idx[99] + pd.Timedelta(minutes=50))
    outside = (idx[-1] + pd.Timedelta(hours=5), idx[-1] + pd.Timedelta(hours=6))
    inside, boundary = split_windows([inside_w, crossing, outside], part)
    assert inside == [inside_w]
    assert boundary == [crossing]
    assert windows_in_part([inside_w, crossing, outside], part) == ([inside_w], 1)


def test_drop_alerts_in_windows():
    idx = pd.date_range(T0, periods=200, freq="5min")
    kept, dropped = drop_alerts_in_windows(_alerts([idx[10], idx[95]]), [(idx[90], idx[120])])
    assert kept["time"].tolist() == [idx[10]]
    assert dropped["time"].tolist() == [idx[95]]
    # nothing to drop: unchanged; empty alerts: no error
    k2, d2 = drop_alerts_in_windows(_alerts([idx[10]]), [])
    assert len(k2) == 1 and len(d2) == 0
    k3, d3 = drop_alerts_in_windows(_alerts([]), [(idx[90], idx[120])])
    assert len(k3) == 0 and len(d3) == 0


def test_alert_in_excluded_window_is_not_a_false_alarm():
    idx = pd.date_range(T0, periods=100, freq="5min")
    part = pd.DataFrame({"value": 0.0}, index=idx)
    crossing = (idx[90], idx[99] + pd.Timedelta(minutes=50))
    inside, boundary = split_windows([crossing], part)
    kept, _ = drop_alerts_in_windows(_alerts([idx[95]]), boundary)
    m = evaluate_events(inside, kept["time"], idx[0], idx[-1])
    assert m["n_alerts"] == 0 and m["n_false_alarms"] == 0


def _make(root, wins, n=2000):
    idx = pd.date_range(T0, periods=n, freq="5min")
    rng = np.random.default_rng(0)
    v = 10 + 2 * np.sin(2 * np.pi * np.arange(n) / 288) + rng.normal(0, 0.3, n)
    for s, e in wins:
        v[s : e + 1] += 8
    (root / "data" / "syn").mkdir(parents=True)
    (root / "labels").mkdir()
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False)
    wj = [[idx[s].strftime("%Y-%m-%d %H:%M:%S.000000"),
           idx[e].strftime("%Y-%m-%d %H:%M:%S.000000")] for s, e in wins]
    (root / "labels" / "combined_windows.json").write_text(json.dumps({KEY: wj}))
    return root, idx


def test_run_one_leaves_out_alerts_of_boundary_window(tmp_path):
    # n=2000: val = rows 1200..1599. Window 1580..1620 crosses the val/test edge.
    root, idx = _make(tmp_path / "a", [(400, 430), (1300, 1330), (1580, 1620)])
    r = run_one(KEY, "iforest", root=root)
    assert r["n_boundary"] == 1
    assert r["metrics"]["n_windows"] == 1
    assert len(r["alerts_excluded"]) > 0
    assert not r["alerts"]["time"].between(idx[1580], idx[-1]).any()
    assert r["metrics"]["n_alerts"] == len(r["alerts"])


class _Stub:
    """Detector that scores 10 inside [lo, hi] and 1 elsewhere."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def score(self, X):
        return np.where((X.index >= self.lo) & (X.index <= self.hi), 10.0, 1.0)


def test_learning_gate_leaves_out_alerts_of_boundary_window(tmp_path):
    # dev = first 1600 rows, 5 chunks of 320. Chunk index 3 = rows 960..1279.
    # Label window 950..985 crosses the start of that chunk. The stub flags only 950..975;
    # persistence (3 of 5) lets the last alert fire up to 2 steps later, still inside 950..985.
    root, _ = _make(tmp_path / "b", [(950, 985)])
    sd = prepare_series(root, KEY)
    idx = sd["dev"].index
    res = eval_on_chunk(_Stub(idx[950], idx[975]), sd, 3, 3, 99.0, ALERTS)
    m = res["metrics"]
    assert res["n_boundary"] == 1
    assert m["n_windows"] == 0
    assert m["n_alerts"] == 0 and m["n_false_alarms"] == 0