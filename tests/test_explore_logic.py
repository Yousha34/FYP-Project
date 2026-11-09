import json

import numpy as np
import pandas as pd

from src.dashboard.explore_logic import (
    default_alert_settings,
    default_settings,
    display_window_table,
    load_chosen,
    pooled_table,
    run_bundle,
    window_matrix,
)

KEY = "syn/x.csv"
N = 2000  # 60/20/20 -> val rows 1200..1599
T0 = pd.Timestamp("2014-01-01", tz="UTC")
WIN = (1300, 1330)  # inside validation


def _make(root, labelled=True):
    idx = pd.date_range(T0, periods=N, freq="5min")
    rng = np.random.default_rng(0)
    v = 10 + 2 * np.sin(2 * np.pi * np.arange(N) / 288) + rng.normal(0, 0.3, N)
    v[WIN[0] : WIN[1] + 1] += 8
    (root / "data" / "syn").mkdir(parents=True)
    (root / "labels").mkdir()
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False)
    fmt = "%Y-%m-%d %H:%M:%S.000000"
    data = {KEY: [[idx[WIN[0]].strftime(fmt), idx[WIN[1]].strftime(fmt)]]} if labelled else {}
    (root / "labels" / "combined_windows.json").write_text(json.dumps(data))
    return root


def test_default_settings_and_load_chosen(tmp_path):
    chosen = {"iforest": {"params": {"n_estimators": 400}, "pct": 99.9},
              "alerts": {"k": 2, "n": 4, "cooldown_minutes": 30}}
    assert default_settings("iforest", chosen) == {"params": {"n_estimators": 400}, "pct": 99.9}
    assert default_settings("lof", chosen) == {"params": {"n_neighbors": 20}, "pct": 99.0}
    assert default_settings("zscore") == {"params": {}, "pct": 99.0}
    assert default_alert_settings(chosen) == {"k": 2, "n": 4, "cooldown_minutes": 30}
    assert default_alert_settings()["k"] == 3
    assert load_chosen(tmp_path / "nope.yaml") == {}


def test_labelled_bundle_is_consistent_with_metrics(tmp_path):
    b = run_bundle(_make(tmp_path / "a"), KEY, "zscore", {}, 99.0, 3, 5, 15)
    m, wt = b["result"]["metrics"], b["window_table"]
    assert len(wt) == 1 and int(wt["detected"].sum()) == m["n_detected"]
    kinds = b["alerts"]["kind"]
    assert (kinds == "true").sum() == m["n_true_alerts"]
    assert (kinds == "false").sum() == len(b["false_alarms"]) == m["n_false_alarms"]
    assert b["summary"]["headline"].startswith("1 real windows")
    assert list(b["val"].index) == list(b["result"]["scores"].index)


def test_unlabelled_bundle_has_no_windows_or_false_alarms(tmp_path):
    b = run_bundle(_make(tmp_path / "u", labelled=False), KEY, "zscore", {}, 99.0, 3, 5, 15)
    assert b["window_table"].empty and b["false_alarms"].empty
    assert set(b["alerts"]["kind"]) <= {"n/a"}
    assert b["summary"]["headline"].startswith("No labels")


def test_display_window_table_status(tmp_path):
    b = run_bundle(_make(tmp_path / "a"), KEY, "zscore", {}, 99.0, 3, 5, 15)
    t = display_window_table(b["window_table"])
    assert t.columns[0] == "status" and "detected" not in t.columns
    assert t["status"].tolist() == ["CAUGHT" if d else "MISSED"
                                    for d in b["window_table"]["detected"]]


def test_pooled_table_counts(tmp_path):
    lab = _make(tmp_path / "a")
    unl = _make(tmp_path / "b", labelled=False)
    by_model, total_alerts = {}, {}
    for mdl in ("zscore", "iforest"):
        r1 = run_bundle(lab, KEY, mdl, {}, 99.0, 3, 5, 15)["result"]
        r2 = run_bundle(unl, KEY, mdl, {}, 99.0, 3, 5, 15)["result"]
        by_model[mdl] = [r1, r2]
        total_alerts[mdl] = r1["metrics"]["n_alerts"] + r2["metrics"]["n_alerts"]
    t = pooled_table(by_model).set_index("model")
    for mdl in ("zscore", "iforest"):
        assert (t.loc[mdl, "series"], t.loc[mdl, "labelled"], t.loc[mdl, "windows"]) == (2, 1, 1)
        assert t.loc[mdl, "caught"] + t.loc[mdl, "missed"] == 1
        assert t.loc[mdl, "alerts"] == total_alerts[mdl]
    only_unl = pooled_table({"zscore": [by_model["zscore"][1]]})
    assert only_unl.loc[0, "labelled"] == 0 and np.isnan(only_unl.loc[0, "f1"])


def test_window_matrix(tmp_path):
    root = _make(tmp_path / "a")
    bundles = {m: run_bundle(root, KEY, m, {}, 99.0, 3, 5, 15) for m in ("zscore", "iforest")}
    mx = window_matrix(bundles)
    assert list(mx.columns) == ["window_start", "window_end", "zscore", "iforest"]
    assert len(mx) == 1
    assert all(v == "MISSED" or v.startswith("caught") for v in mx.loc[0, ["zscore", "iforest"]])
    assert window_matrix({}).empty