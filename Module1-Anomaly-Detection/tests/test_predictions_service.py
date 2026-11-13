from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.experiments import gen_policies as gp
from src.predictions import service
from src.predictions.service import IncompatibleSeries, predict_series
from src.predictions.store import PredictionStore
from src.predictions.strategy import load_strategy, recipe_hash
from src.predictions.types import ACCURACY_KEYS

STRATEGY_JSON = Path("experiments/strategies/adapt_zscore/v1/strategy.json")
KEY = "syn/s1.csv"


@pytest.fixture
def strategy():
    if not STRATEGY_JSON.exists():
        pytest.skip("run the strategy save step first (adapt_zscore v1)")
    return replace(load_strategy(STRATEGY_JSON), min_rows=500)


def _root(tmp_path, n=2500, step="5min"):
    """A NAB-like root with data only. There is deliberately no labels/ folder."""
    idx = pd.date_range("2014-04-01", periods=n, freq=step)
    rng = np.random.default_rng(0)
    v = 50 + 5 * np.sin(np.arange(n) / 50) + rng.normal(0, 0.5, n)
    v[int(n * 0.7):int(n * 0.7) + 20] += 40  # a clear burst inside the prediction region
    d = tmp_path / "nab" / "data" / "syn"
    d.mkdir(parents=True)
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        d / "s1.csv", index=False)
    return tmp_path / "nab"


def test_prediction_is_saved_pinned_and_verified(tmp_path, strategy):
    root, store = _root(tmp_path), PredictionStore(tmp_path / "p")
    rec = predict_series(root, KEY, strategy, store=store)
    assert rec.status == "completed", rec.error
    assert (rec.strategy_id, rec.strategy_version) == (strategy.strategy_id, strategy.version)
    assert rec.strategy_hash == recipe_hash(strategy)
    scores, alerts = store.read_outputs(rec.prediction_id)
    assert len(scores) == rec.details["n_eval_rows"] and len(alerts) == rec.details["n_alerts"]
    assert len(alerts) >= 1  # the injected burst
    assert set(alerts["time"]) <= set(scores["time"])
    assert (scores["flagged"] == (scores["score"] > scores["threshold"])).all()
    assert not ACCURACY_KEYS & set(rec.details)  # a prediction carries no accuracy numbers
    assert store.list_evaluations(rec.prediction_id) == []


def test_only_the_last_55_percent_is_predicted(tmp_path, strategy):
    root, store = _root(tmp_path), PredictionStore(tmp_path / "p")
    rec = predict_series(root, KEY, strategy, store=store)
    scores, _ = store.read_outputs(rec.prediction_id)
    n = 2500
    first = int(n * (gp.FIT_FRAC + gp.CAL_FRAC))
    all_times = pd.date_range("2014-04-01", periods=n, freq="5min", tz="UTC")
    assert len(scores) == n - first
    assert scores["time"].iloc[0] == all_times[first]


def test_it_never_needs_or_reads_labels(tmp_path, strategy, monkeypatch):
    root = _root(tmp_path)
    assert not (root / "labels").exists()

    def boom(*a, **k):
        raise AssertionError("labels were read")

    monkeypatch.setattr(gp, "labels_for_series", boom)
    rec = predict_series(root, KEY, strategy, store=PredictionStore(tmp_path / "p"))
    assert rec.status == "completed", rec.error


def test_same_input_gives_the_same_prediction(tmp_path, strategy):
    root, store = _root(tmp_path), PredictionStore(tmp_path / "p")
    a = predict_series(root, KEY, strategy, store=store)
    b = predict_series(root, KEY, strategy, store=store)
    assert a.prediction_id != b.prediction_id and a.input_sha256 == b.input_sha256
    pd.testing.assert_frame_equal(store.read_outputs(a.prediction_id)[0],
                                  store.read_outputs(b.prediction_id)[0])


def test_incompatible_series_is_refused_and_leaves_no_record(tmp_path, strategy):
    root = _root(tmp_path, step="10min")
    store = PredictionStore(tmp_path / "p")
    with pytest.raises(IncompatibleSeries, match="interval"):
        predict_series(root, KEY, strategy, store=store)
    assert store.list_predictions() == []


def test_changed_layout_is_refused(tmp_path, strategy):
    bad = replace(strategy, layout={"fit": 0.4, "cal": 0.2, "eval_from": 0.6})
    with pytest.raises(IncompatibleSeries, match="layout"):
        predict_series(_root(tmp_path), KEY, bad, store=PredictionStore(tmp_path / "p"))


def test_a_crash_is_stored_as_a_failed_prediction(tmp_path, strategy, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(service, "fit_adapt", boom)
    store = PredictionStore(tmp_path / "p")
    rec = predict_series(_root(tmp_path), KEY, strategy, store=store)
    assert rec.status == "failed" and "model exploded" in rec.error
    assert store.read_prediction(rec.prediction_id).status == "failed"
    with pytest.raises(Exception):  # noqa: B017 - StoreError: no outputs for a failed run
        store.read_outputs(rec.prediction_id)


def test_weak_strategy_still_runs_but_carries_its_warning(tmp_path, strategy):
    weak = replace(strategy, status="not_supported")
    rec = predict_series(_root(tmp_path), KEY, weak, store=PredictionStore(tmp_path / "p"))
    assert rec.status == "completed"
    assert "NOT SUPPORTED" in rec.details["warning"] and rec.details["strategy_status"] == "not_supported"