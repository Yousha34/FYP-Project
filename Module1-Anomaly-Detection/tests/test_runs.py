import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.experiments.runs import (
    LEGACY_ID,
    MODELS,
    choose_config,
    create_experiment,
    final_results,
    freeze_experiment,
    get_state,
    legacy_info,
    list_experiments,
    make_exp_id,
    read_meta,
    run_final,
    series_set_hash,
    sha256_file,
    tune_experiment,
)

N = 2000  # 60/20/20 -> train 0..1199, val 1200..1599, test 1600..1999
T0 = pd.Timestamp("2014-01-01", tz="UTC")
WINS = [(400, 430), (1300, 1330), (1700, 1730)]  # train, val, test
SMALL_GRID = {"zscore": [{}], "iforest": [{"n_estimators": 50}], "lof": [{"n_neighbors": 10}],
              "ocsvm": [{"nu": 0.02}]}
SMALL_PCTS = (99.0, 99.9)


def _make_root(root, names=("a", "b"), unlabelled=()):
    idx = pd.date_range(T0, periods=N, freq="5min")
    (root / "data" / "syn").mkdir(parents=True)
    (root / "labels").mkdir()
    fmt = "%Y-%m-%d %H:%M:%S.000000"
    labels = {}
    for i, name in enumerate(names):
        rng = np.random.default_rng(i)
        v = 10 + 2 * np.sin(2 * np.pi * np.arange(N) / 288) + rng.normal(0, 0.3, N)
        for s, e in WINS:
            v[s : e + 1] += 8
        pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
            root / "data" / "syn" / f"{name}.csv", index=False)
        if name not in unlabelled:
            labels[f"syn/{name}.csv"] = [[idx[s].strftime(fmt), idx[e].strftime(fmt)]
                                         for s, e in WINS]
    (root / "labels" / "combined_windows.json").write_text(json.dumps(labels))
    return root


def test_ids_are_deterministic_and_order_independent():
    assert series_set_hash(["b", "a"]) == series_set_hash(["a", "b"])
    assert series_set_hash(["a"]) != series_set_hash(["a", "b"])
    now = datetime(2026, 11, 1, 12, 0, 0)
    assert make_exp_id("nab", ["a", "b"], now) == f"nab_{series_set_hash(['a', 'b'])}_20261101_120000"


def test_create_experiment_rules(tmp_path):
    root = _make_root(tmp_path / "r", names=("a", "b", "u"), unlabelled=("u",))
    base = tmp_path / "runs"
    with pytest.raises(ValueError):
        create_experiment("syn", root, [], base)
    with pytest.raises(ValueError):
        create_experiment("syn", root, ["syn/a.csv", "syn/a.csv"], base)
    with pytest.raises(FileNotFoundError):
        create_experiment("syn", root, ["syn/nope.csv"], base)
    with pytest.raises(ValueError, match="unlabelled"):
        create_experiment("syn", root, ["syn/a.csv", "syn/u.csv"], base)
    exp = create_experiment("syn", root, ["syn/a.csv", "syn/b.csv"], base)
    assert get_state(exp, base) == "created"
    assert read_meta(exp, base)["series"] == ["syn/a.csv", "syn/b.csv"]


def test_full_flow_tune_freeze_final_once(tmp_path):
    root = _make_root(tmp_path / "r")
    base = tmp_path / "runs"
    exp = create_experiment("syn", root, ["syn/a.csv", "syn/b.csv"], base)

    with pytest.raises(ValueError):  # not tuned yet
        freeze_experiment(exp, base)
    with pytest.raises(ValueError):  # not frozen yet
        run_final(exp, base)

    df, chosen = tune_experiment(exp, base, grid=SMALL_GRID, pcts=SMALL_PCTS)
    assert get_state(exp, base) == "tuned"
    assert set(chosen) >= set(MODELS) | {"alerts"} and len(df) == 4 * len(SMALL_PCTS)
    tune_experiment(exp, base, grid=SMALL_GRID, pcts=SMALL_PCTS)  # may be repeated before freeze
    assert not (tmp_path / "runs" / exp / "FINAL_TEST_DONE").exists()

    sha = freeze_experiment(exp, base)
    assert get_state(exp, base) == "frozen"
    assert sha == sha256_file(tmp_path / "runs" / exp / "chosen_config.yaml")
    assert read_meta(exp, base)["config_sha256"] == sha
    with pytest.raises(PermissionError):
        freeze_experiment(exp, base)
    with pytest.raises(PermissionError):
        tune_experiment(exp, base, grid=SMALL_GRID, pcts=SMALL_PCTS)
    assert final_results(exp, base) is None

    per, pooled = run_final(exp, base)
    assert get_state(exp, base) == "final_done"
    assert pooled["model"].tolist() == list(MODELS)
    assert len(per) == 4 * 2 and (pooled["n_windows"] == 2).all()  # 1 test window x 2 series
    got_per, got_pooled = final_results(exp, base)
    assert len(got_per) == len(per) and got_pooled["model"].tolist() == list(MODELS)
    with pytest.raises(PermissionError):
        run_final(exp, base)


def test_config_changed_after_freeze_blocks_final(tmp_path):
    root = _make_root(tmp_path / "r")
    base = tmp_path / "runs"
    exp = create_experiment("syn", root, ["syn/a.csv", "syn/b.csv"], base)
    tune_experiment(exp, base, grid=SMALL_GRID, pcts=SMALL_PCTS)
    freeze_experiment(exp, base)
    cfg = tmp_path / "runs" / exp / "chosen_config.yaml"
    cfg.write_text(cfg.read_text() + "\n# edited\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="changed"):
        run_final(exp, base)
    assert not (tmp_path / "runs" / exp / "FINAL_TEST_DONE").exists()


def test_failed_final_leaves_no_marker_and_no_results(tmp_path):
    root = _make_root(tmp_path / "r")
    base = tmp_path / "runs"
    exp = create_experiment("syn", root, ["syn/a.csv", "syn/b.csv"], base)
    tune_experiment(exp, base, grid=SMALL_GRID, pcts=SMALL_PCTS)
    freeze_experiment(exp, base)
    (root / "data" / "syn" / "b.csv").unlink()  # make the final run crash
    with pytest.raises(FileNotFoundError):
        run_final(exp, base)
    d = tmp_path / "runs" / exp
    assert not (d / "FINAL_TEST_DONE").exists() and not (d / "results").exists()
    assert get_state(exp, base) == "frozen"  # test was not "used up"


def test_choose_config_tie_break_and_nan():
    def row(model, params, pct, f1):
        return {"model": model, "params": json.dumps(params, sort_keys=True), "pct": pct, "f1": f1}

    df = pd.DataFrame([
        row("iforest", {"n_estimators": 200}, 99.0, 0.5601),   # default
        row("iforest", {"n_estimators": 400}, 99.9, 0.5599),   # rounds to the same 0.56
        row("lof", {"n_neighbors": 20}, 99.0, 0.40),
        row("lof", {"n_neighbors": 40}, 99.9, 0.50),            # clearly better -> wins
        row("ocsvm", {"nu": 0.02}, 99.0, float("nan")),         # NaN counts as 0
        row("ocsvm", {"nu": 0.05}, 97.0, 0.0),
        row("zscore", {}, 99.0, 0.2),
    ])
    _, chosen = choose_config(df)
    assert chosen["iforest"] == {"params": {"n_estimators": 200}, "pct": 99.0}
    assert chosen["lof"] == {"params": {"n_neighbors": 40}, "pct": 99.9}
    assert chosen["ocsvm"] == {"params": {"nu": 0.02}, "pct": 99.0}
    assert chosen["zscore"]["pct"] == 99.0 and chosen["alerts"]["k"] == 3


def test_legacy_experiment_is_read_only_and_listed(tmp_path):
    d = tmp_path / "experiments"
    (d / "results" / "TEST_x").mkdir(parents=True)
    assert legacy_info(d) is None
    (d / "chosen_config.yaml").write_text("iforest: {}\n")
    (d / "selected_series.yaml").write_text("series:\n  - a/b.csv\n")
    pd.DataFrame({"model": ["zscore"], "n_windows": [9]}).to_csv(
        d / "results" / "TEST_x" / "table_a_pooled.csv", index=False)
    pd.DataFrame({"model": ["zscore"], "series": ["a/b.csv"]}).to_csv(
        d / "results" / "TEST_x" / "per_series.csv", index=False)

    info = legacy_info(d)
    assert info["state"] == "frozen" and info["locked"] and info["series"] == ["a/b.csv"]
    assert info["hash_ok"] is False  # not the recorded NAB-10 hash
    assert legacy_info(d, expected_sha=sha256_file(d / "chosen_config.yaml"))["hash_ok"] is True

    (d / "FINAL_TEST_DONE").write_text(f"final test run, results in {d / 'results' / 'TEST_x'}\n")
    info = legacy_info(d)
    assert info["state"] == "final_done" and info["results_dir"].endswith("TEST_x")
    assert get_state(LEGACY_ID, legacy_dir=d) == "final_done"
    per, pooled = final_results(LEGACY_ID, legacy_dir=d)
    assert pooled.loc[0, "n_windows"] == 9 and len(per) == 1
    assert [e["exp_id"] for e in list_experiments(tmp_path / "runs", d)] == [LEGACY_ID]