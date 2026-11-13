import json

import numpy as np
import pandas as pd
import pytest

from src.experiments import gen_policies as gp
from src.experiments.generalization import save_split, split_hash

T0 = pd.Timestamp("2014-01-01", tz="UTC")
N = 2500  # Policy T: train 0..1499, val 1500..1999, test 2000..2499.
          # Policy A: evaluation starts at row 1125 (45%).
WINS = [(500, 530), (1300, 1330), (1700, 1730), (2100, 2130)]
SOURCE, TARGETS = ["syn/s0.csv", "syn/s1.csv"], ["syn/t0.csv", "syn/t1.csv"]
CFG = {"zscore": {"params": {}, "pct": 97.0},
       "iforest": {"params": {"n_estimators": 20}, "pct": 99.0},
       "alerts": {"k": 3, "n": 5, "cooldown_minutes": 15}}


def _make(root, tail_offset=0.0, from_row=2000):
    idx = pd.date_range(T0, periods=N, freq="5min")
    (root / "data" / "syn").mkdir(parents=True)
    (root / "labels").mkdir()
    labels = {}
    for seed, key in enumerate(SOURCE + TARGETS):
        rng = np.random.default_rng(seed)
        v = 10 + 2 * np.sin(2 * np.pi * np.arange(N) / 288) + rng.normal(0, 0.3, N)
        for s, e in WINS:
            v[s : e + 1] += 8
        v[from_row:] += tail_offset
        pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
            root / "data" / key, index=False)
        labels[key] = [[idx[s].strftime("%Y-%m-%d %H:%M:%S.000000"),
                        idx[e].strftime("%Y-%m-%d %H:%M:%S.000000")] for s, e in WINS]
    (root / "labels" / "combined_windows.json").write_text(json.dumps(labels))
    return root


@pytest.fixture
def root(tmp_path):
    return _make(tmp_path / "a")


def test_policy_a_layout_and_label_blindness(root, monkeypatch):
    df, feats = gp._prepare(root, TARGETS[0])

    def boom(*a, **k):
        raise AssertionError("labels were read while fitting")

    monkeypatch.setattr(gp, "labels_for_series", boom)
    _det, thr, eval_df = gp.fit_adapt(df, feats, "iforest", {"n_estimators": 20}, 99.0)
    assert np.isfinite(thr)
    assert eval_df.index[0] == df.index[int(len(df) * gp.EVAL_START)]
    assert eval_df.index[-1] == df.index[-1]


def test_policy_a_ignores_the_eval_region(root):
    df, feats = gp._prepare(root, TARGETS[0])
    _, thr1, _ = gp.fit_adapt(df, feats, "iforest", {"n_estimators": 20}, 99.0)
    df2 = df.copy()
    df2.loc[df2.index[int(len(df) * gp.EVAL_START):], "value"] += 100.0
    _, thr2, _ = gp.fit_adapt(df2, gp.build_features(df2), "iforest", {"n_estimators": 20}, 99.0)
    assert thr1 == thr2


def test_policy_t_ignores_source_test_part(tmp_path):
    a = gp.load_source(_make(tmp_path / "a"), SOURCE)
    b = gp.load_source(_make(tmp_path / "b", tail_offset=50.0, from_row=2000), SOURCE)
    _, thr_a, cols_a = gp.fit_transfer(a, "iforest", {"n_estimators": 20}, 99.0)
    _, thr_b, cols_b = gp.fit_transfer(b, "iforest", {"n_estimators": 20}, 99.0)
    assert thr_a == thr_b and cols_a == cols_b


def test_run_group_pooling_and_verdict(root):
    split = {"source": SOURCE, "selection": TARGETS, "holdout": []}
    per = gp._run_group(split, "selection", root, CFG, models=("zscore", "iforest"))
    assert set(zip(per["policy"], per["model"], strict=True)) == {
        ("A", "zscore"), ("A", "iforest"), ("T", "iforest")}
    assert len(per) == 6
    pooled = gp.pooled_table(per)
    row = pooled[(pooled["subset"] == "all") & (pooled["policy"] == "A")
                 & (pooled["model"] == "iforest")].iloc[0]
    sub = per[(per["policy"] == "A") & (per["model"] == "iforest")]
    assert row["n_windows"] == sub["n_windows"].sum() == 6  # 3 windows x 2 series
    verdict = gp.verdict_table(pooled)
    assert set(zip(verdict["policy"], verdict["model"], strict=True)) == {
        ("A", "iforest"), ("T", "iforest")}
    assert set(verdict["verdict"]) <= {"supported", "mixed", "not supported"}


def test_verdict_rule_uses_f1_and_false_alarm_limit():
    def row(subset, policy, model, f1, fa):
        return {"subset": subset, "policy": policy, "model": model, "f1": f1,
                "false_alarms_per_day": fa}
    rows = []
    for s in ("real", "no_tweets"):
        rows += [row(s, "A", "zscore", 0.5, 1.0),
                 row(s, "A", "iforest", 0.6, 1.1),   # better F1, FA at the limit -> ok
                 row(s, "T", "iforest", 0.6, 1.2)]   # FA above 1.10x -> fail
    v = gp.verdict_table(pd.DataFrame(rows)).set_index(["policy", "model"])
    assert v.at[("A", "iforest"), "verdict"] == "supported"
    assert v.at[("T", "iforest"), "verdict"] == "not supported"


def _saved_split(tmp_path):
    split = {"seed": 0, "min_rows": 0, "step_minutes": 5.0, "source": SOURCE,
             "selection": TARGETS[:1], "holdout": TARGETS[1:], "excluded": {}}
    split["sha256"] = split_hash(split)
    return save_split(split, base=tmp_path / "gen", name="s")


def _fake_selection(path):
    sel = path.parent / "selection_x"
    sel.mkdir()
    (sel / "verdict.csv").write_text("x\n")


def test_run_selection_never_touches_the_holdout(root, tmp_path, monkeypatch):
    p = _saved_split(tmp_path)
    monkeypatch.setattr(gp, "read_config", lambda *_a, **_k: CFG)
    per, _, _ = gp.run_selection(p, nab_root=root, models=("zscore", "iforest"))
    assert set(per["series"]) == set(TARGETS[:1])
    assert set(per["policy"]) == {"A"}


def test_holdout_needs_baseline_and_a_selection_run_first(root, tmp_path):
    p = _saved_split(tmp_path)
    with pytest.raises(ValueError):
        gp.run_holdout(p, root, models=("iforest",), cfg=CFG)  # no baseline
    with pytest.raises(ValueError):
        gp.run_holdout(p, root, models=("zscore", "iforest"), cfg=CFG)  # no selection run yet
    assert not (p.parent / "HOLDOUT_DONE").exists()


def test_holdout_runs_once_and_only_on_holdout_series(root, tmp_path):
    p = _saved_split(tmp_path)
    _fake_selection(p)
    per, _pooled, _verdict = gp.run_holdout(p, root, models=("zscore", "iforest"), cfg=CFG)
    assert set(per["series"]) == set(TARGETS[1:])
    assert set(per["policy"]) == {"A"}
    assert (p.parent / "HOLDOUT_DONE").exists()
    with pytest.raises(PermissionError):
        gp.run_holdout(p, root, models=("zscore", "iforest"), cfg=CFG)