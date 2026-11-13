import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_CFG
from src.experiments import gen_policies as gp
from src.experiments.runs import ALERTS
from src.pipeline import DETECTORS
from src.predictions import strategy as st

T0 = pd.Timestamp("2014-01-01", tz="UTC")


def _s(**kw):
    base = {"strategy_id": "adapt_zscore", "version": 1,
            "detector": {"model": "zscore", "params": {}}, "percentile": 97.0,
            "alert_policy": dict(st.ALERT_POLICY), "layout": dict(st.LAYOUT),
            "feature_cfg": copy.deepcopy(FEATURE_CFG)}
    base.update(kw)
    return st.Strategy(**base)


# ---- consistency with the code that produced the evidence ----

def test_constants_match_the_experiment_and_the_pipeline():
    assert set(st.MODELS) == set(DETECTORS)
    assert st.LAYOUT == {"fit": gp.FIT_FRAC, "cal": gp.CAL_FRAC, "eval_from": gp.EVAL_START}
    assert st.ALERT_POLICY == ALERTS


def test_module_does_not_know_about_labels():
    assert not hasattr(st, "labels_for_series")


# ---- validation ----

def test_valid_strategy_has_no_problems():
    assert st.validate_strategy(_s()) == []


@pytest.mark.parametrize("change", [
    {"detector": {"model": "nope", "params": {}}},
    {"percentile": 100.0},
    {"alert_policy": {"k": 6, "n": 5, "cooldown_minutes": 15}},
    {"alert_policy": {"k": 3, "n": 5}},
    {"layout": {"fit": 0.3, "cal": 0.15, "eval_from": 0.5}},
    {"execution_policy": "transfer"},
    {"status": "great"},
    {"feature_cfg": {"windows": {}}},
    {"version": 0},
])
def test_invalid_recipes_are_reported(change):
    assert st.validate_strategy(_s(**change))


def test_validate_for_series():
    s = _s()
    ok = {"rows": 4000, "interval_minutes": 5.0, "offgrid_frac": 0.0}
    assert st.validate_strategy_for_series(s, ok) == []
    assert any("interval" in x for x in st.validate_strategy_for_series(
        s, {**ok, "interval_minutes": 60.0}))
    assert any("rows" in x for x in st.validate_strategy_for_series(s, {**ok, "rows": 500}))
    assert any("off the grid" in x for x in st.validate_strategy_for_series(
        s, {**ok, "offgrid_frac": 0.7}))
    assert any("missing" in x for x in st.validate_strategy_for_series(s, {"rows": 4000}))
    bad = st.validate_strategy_for_series(_s(percentile=0.0), ok)
    assert bad and all(x.startswith("strategy is invalid") for x in bad)


def test_series_meta_reads_values_only(tmp_path):
    def write(name, n, jitter):
        idx = pd.date_range(T0, periods=n, freq="5min")
        if jitter:
            idx = idx.where(np.arange(n) % 2 == 0, idx + pd.Timedelta(seconds=100))
        p = tmp_path / name
        pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
                      "value": np.arange(n) % 7}).to_csv(p, index=False)
        return p

    clean = st.series_meta(write("a.csv", 2500, False))
    assert clean == {"rows": 2500, "interval_minutes": 5.0, "offgrid_frac": 0.0}
    assert st.series_meta(write("b.csv", 2501, True))["offgrid_frac"] > 0.3


# ---- identity ----

def test_hash_covers_the_recipe_but_not_evidence_status_or_parent():
    a = _s()
    assert st.recipe_hash(a) == st.recipe_hash(_s())
    assert st.recipe_hash(a) != st.recipe_hash(_s(percentile=99.0))
    assert st.recipe_hash(a) != st.recipe_hash(_s(version=2))
    assert st.recipe_hash(a) == st.recipe_hash(
        _s(status="baseline", parent="adapt_zscore@v0", evidence={"x": 1}))


# ---- save / load ----

def test_save_load_roundtrip_and_immutability(tmp_path):
    s = _s(status="baseline", evidence={"holdout": {"verdict": None}})
    p = st.save_strategy(s, base=tmp_path)
    assert p == tmp_path / "adapt_zscore" / "v1" / "strategy.json"
    loaded = st.load_strategy(p)
    assert loaded == s and st.recipe_hash(loaded) == st.recipe_hash(s)
    with pytest.raises(FileExistsError):
        st.save_strategy(s, base=tmp_path)
    assert st.save_strategy(_s(version=2), base=tmp_path).exists()  # a new version is fine
    assert [x.version for x in st.list_strategies(tmp_path)] == [1, 2]


def test_save_refuses_an_invalid_strategy(tmp_path):
    with pytest.raises(ValueError):
        st.save_strategy(_s(percentile=0.0), base=tmp_path)
    assert not list(tmp_path.glob("*"))


def test_tampered_or_unknown_content_is_rejected(tmp_path):
    p = st.save_strategy(_s(), base=tmp_path)
    data = json.loads(p.read_text(encoding="utf-8"))

    p.write_text(json.dumps({**data, "percentile": 50.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        st.load_strategy(p)

    p.write_text(json.dumps({**data, "surprise": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        st.load_strategy(p)

    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        st.list_strategies(tmp_path)  # a corrupt file is never skipped silently


# ---- evidence and the built-in strategies ----

def _split_dir(tmp_path, holdout_verdict):
    d = tmp_path / "split"
    d.mkdir()
    (d / "split.json").write_text(json.dumps({"sha256": "abc"}), encoding="utf-8")
    (d / "HOLDOUT_DONE").write_text("{}", encoding="utf-8")  # a file, not a results folder
    for group in ("selection", "holdout"):
        run = d / f"{group}_20261110_100000"
        run.mkdir()
        rows = [{"subset": sub, "policy": "A", "model": m, "n_windows": 4,
                 "f1": 0.5 if m == "zscore" else 0.2, "false_alarms_per_day": 1.0}
                for m in ("zscore", "iforest") for sub in ("real", "no_tweets", "all")]
        pd.DataFrame(rows).to_csv(run / "pooled.csv", index=False)
        verdict = holdout_verdict if group == "holdout" else "mixed"
        pd.DataFrame([{"policy": "A", "model": "iforest", "verdict": verdict}]).to_csv(
            run / "verdict.csv", index=False)
    return d


def test_evidence_is_read_from_the_result_files(tmp_path):
    d = _split_dir(tmp_path, "not supported")
    ev = st.evidence_from_split_dir(d, "iforest")
    assert ev["split_sha256"] == "abc"
    assert ev["holdout"]["verdict"] == "not supported" and ev["selection"]["verdict"] == "mixed"
    assert set(ev["holdout"]["pooled"]) == {"real", "no_tweets"}
    assert ev["holdout"]["pooled"]["real"]["f1"] == pytest.approx(0.2)
    assert st.evidence_from_split_dir(d, "zscore")["holdout"]["verdict"] is None


@pytest.mark.parametrize(("verdict", "status"), [
    ("supported", "supported"), ("mixed", "experimental"), ("not supported", "not_supported")])
def test_builtin_strategies_take_status_from_the_holdout_verdict(tmp_path, verdict, status):
    z, i = st.make_builtin_strategies(_split_dir(tmp_path, verdict))
    assert (z.strategy_id, z.status) == ("adapt_zscore", "baseline")
    assert (i.strategy_id, i.status) == ("adapt_iforest", status)
    assert st.validate_strategy(z) == [] and st.validate_strategy(i) == []
    assert i.detector == {"model": "iforest", "params": {"n_estimators": 400}}
    assert (z.percentile, i.percentile) == (97.0, 99.9)


def test_status_without_holdout_is_experimental():
    assert st.status_from_evidence({"holdout": None}) == "experimental"


def test_warning_text_per_status():
    assert st.warning(_s(status="supported")) is None
    assert "Baseline" in st.warning(_s(status="baseline"))
    assert "NOT SUPPORTED" in st.warning(_s(status="not_supported"))