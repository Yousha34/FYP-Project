from src.dashboard.explore_logic import pooled_table, run_bundle
from src.dashboard.plots import comparison_bars, detection_figure, score_figure
from tests.test_explore_logic import KEY, _make


def test_detection_figure_labelled_and_unlabelled(tmp_path):
    b = run_bundle(_make(tmp_path / "a"), KEY, "zscore", {}, 99.0, 3, 5, 15)
    fig = detection_figure(b)
    assert len(fig.layout.shapes) == len(b["window_table"]) == 1
    assert fig.data[0].name == "value"
    u = run_bundle(_make(tmp_path / "u", labelled=False), KEY, "zscore", {}, 99.0, 3, 5, 15)
    assert len(detection_figure(u).layout.shapes) == 0


def test_score_figure_has_threshold_line(tmp_path):
    b = run_bundle(_make(tmp_path / "a"), KEY, "iforest", {}, 99.0, 3, 5, 15)
    assert len(score_figure(b).layout.shapes) == 1


def test_comparison_bars(tmp_path):
    b = run_bundle(_make(tmp_path / "a"), KEY, "zscore", {}, 99.0, 3, 5, 15)
    fig = comparison_bars(pooled_table({"zscore": [b["result"]]}))
    assert [t.name for t in fig.data] == ["caught", "missed", "false alarms"]
    assert list(fig.data[0].x) == ["zscore"]