import pandas as pd
import pytest

from src.dashboard.plots import history_figure
from src.learning.registry import read_active
from src.learning.rounds import read_run, run_learning
from src.learning.view import (
    history_display,
    learning_headline,
    per_series_table,
    registry_table,
)
from tests.test_learning import KEYS, PARAMS, _make_root


def _h(f1, decisions=("initial", "accepted", "rejected"), champs=(1, 2, 2), labelled=2):
    n = len(f1)
    return pd.DataFrame({
        "round": range(1, n + 1), "f1": f1, "recall": [0.5] * n,
        "false_alarms_per_day": [1.0] * n, "alerts_per_day": [2.0] * n,
        "decision": list(decisions), "champion_version": list(champs),
        "labelled_series": [labelled] * n, "windows": [2] * n,
    })


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("learn")
    root = _make_root(base / "root")
    out = run_learning(root, KEYS, "iforest", PARAMS, 99.0, dataset_id="syn", base=base / "runs")
    return out, base / "runs"


def test_headline_labelled_trend_words():
    up = learning_headline(_h([0.2, 0.3, 0.4]))
    assert "R1 0.200 → R2 0.300 → R3 0.400" in up and "F1 went up" in up
    assert "v2" in up and "1 of 2 challengers accepted" in up and "not proof" in up
    assert "F1 went down" in learning_headline(_h([0.5, 0.4, 0.3]))
    assert "F1 did not change" in learning_headline(_h([0.4, 0.1, 0.4]))
    nan = learning_headline(_h([float("nan"), 0.3, 0.4]))
    assert "n/a" in nan and "undefined" in nan


def test_headline_unlabelled_has_no_f1():
    s = learning_headline(_h([float("nan")] * 3, labelled=0))
    assert s.startswith("No labels") and "UNVERIFIED" in s and "F1" not in s
    assert learning_headline(pd.DataFrame()) == "No rounds yet."


def test_history_display_keeps_only_known_columns():
    t = history_display(_h([0.2, 0.3, 0.4]))
    assert t.columns[0] == "round" and "labelled_series" not in t.columns


def test_history_figure_labelled_and_unlabelled():
    lab = history_figure(_h([0.2, 0.3, 0.4]))
    assert [t.name for t in lab.data] == ["F1", "recall", "false alarms/day"]
    assert list(lab.data[0].x) == ["R1 initial", "R2 accepted", "R3 rejected"]
    unl = history_figure(_h([float("nan")] * 3, labelled=0))
    assert [t.name for t in unl.data] == ["alerts/day"]


def test_registry_table_and_per_series_from_a_real_run(real_run):
    out, base = real_run
    t = registry_table(out["run_dir"])
    assert t["version"].tolist() == ["v1", "v2", "v3"]
    active = read_active(out["run_dir"])
    assert (t["status"] != "").sum() == 1 and t.loc[t["version"] == f"v{active}", "status"].iloc[0]
    assert t["trained_on"].tolist() == ["C1-C1", "C1-C2", "C1-C3"]
    assert t.loc[0, "decision"] == "initial" and bool(t.loc[0, "became_champion"])
    assert (t["series"] == 2).all()

    _, _, detail = read_run(out["run_id"], base)
    ps = per_series_table(detail, 3)
    assert ps["series"].tolist() == KEYS and ps["labelled"].all()
    assert (ps["caught"] + ps["missed"] == ps["windows"]).all()
    with pytest.raises(KeyError):
        per_series_table(detail, 9)


def test_per_series_table_unlabelled_has_no_accuracy():
    detail = {"rounds": [{"round": 1, "report": {"u": {"n_alerts": 4, "alerts_per_day": 1.5}}}]}
    ps = per_series_table(detail, 1)
    assert not ps.loc[0, "labelled"] and ps.loc[0, "alerts"] == 4
    for col in ("windows", "caught", "missed", "false_alarms", "f1"):
        assert pd.isna(ps.loc[0, col])