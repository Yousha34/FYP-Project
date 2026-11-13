import json

import pandas as pd

from src.dashboard.explore_logic import series_coverage
from src.experiments.runs import (
    LEGACY_ID,
    create_experiment,
    final_display_table,
    final_marker,
    freeze_experiment,
    latest_tuning,
    read_config,
    read_meta,
    run_final,
    tune_experiment,
)
from tests.test_explore_logic import KEY, _make
from tests.test_runs import SMALL_GRID, SMALL_PCTS, _make_root


def test_series_coverage_counts_windows_per_part(tmp_path):
    root = _make(tmp_path / "a")  # one window, inside validation only
    cov = series_coverage(root, [KEY])
    assert cov.loc[0, "val_windows"] == 1 and cov.loc[0, "test_windows"] == 0
    assert bool(cov.loc[0, "labelled"]) and cov.loc[0, "rows"] == 2000


def test_config_tuning_and_marker_follow_the_flow(tmp_path):
    root = _make_root(tmp_path / "r")
    base = tmp_path / "runs"
    exp = create_experiment("syn", root, ["syn/a.csv", "syn/b.csv"], base)
    assert latest_tuning(exp, base) is None
    assert read_config(exp, "proposed", base) is None and read_config(exp, "chosen", base) is None
    assert final_marker(exp, base) is None

    tune_experiment(exp, base, grid=SMALL_GRID, pcts=SMALL_PCTS)
    t = latest_tuning(exp, base)
    assert t is not None and "f1" in t.columns and len(t) == 4 * len(SMALL_PCTS)
    assert "iforest" in read_config(exp, "proposed", base)
    assert read_config(exp, "chosen", base) is None  # not frozen yet

    freeze_experiment(exp, base)
    assert read_config(exp, "chosen", base) == read_config(exp, "proposed", base)
    assert final_marker(exp, base) is None

    run_final(exp, base)
    marker = final_marker(exp, base)
    assert marker["config_sha256"] == read_meta(exp, base)["config_sha256"]
    assert (tmp_path / "runs" / exp / "results").exists() and marker["results_dir"]


def test_final_display_table_columns_and_missed():
    pooled = pd.DataFrame({
        "model": ["zscore"], "n_windows": [9], "n_detected": [5], "n_alerts": [76],
        "n_false_alarms": [61], "precision": [0.197], "recall": [0.556], "f1": [0.291],
        "false_alarms_per_day": [1.03], "delay_minutes": [515.0],
    })
    t = final_display_table(pooled)
    assert list(t.columns) == ["model", "windows", "caught", "missed", "alerts", "false_alarms",
                               "precision", "recall", "f1", "false_alarms_per_day",
                               "delay_minutes"]
    assert t.loc[0, "missed"] == 4 and t.loc[0, "caught"] == 5


def test_legacy_config_and_marker(tmp_path):
    d = tmp_path / "experiments"
    d.mkdir()
    assert read_config(LEGACY_ID, legacy_dir=d) is None
    (d / "chosen_config.yaml").write_text("iforest:\n  pct: 99.9\n")
    assert read_config(LEGACY_ID, legacy_dir=d) == {"iforest": {"pct": 99.9}}
    assert read_config(LEGACY_ID, "proposed", legacy_dir=d) is None
    assert final_marker(LEGACY_ID, legacy_dir=d) is None
    (d / "FINAL_TEST_DONE").write_text(f"final test run, results in {d / 'results' / 'T'}\n")
    m = final_marker(LEGACY_ID, legacy_dir=d)
    assert m["results_dir"].endswith("T") and m["done_at"] is None
    assert json.dumps(m)  # plain data, safe to show