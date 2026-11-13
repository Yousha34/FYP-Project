import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.predictions_logic import (
    ALERT_STORM_PER_DAY,
    history_table,
    list_series,
    storm_warning,
)
from src.experiments import gen_policies as gp
from src.predictions import service
from src.predictions.service import predict_series
from src.predictions.store import PredictionStore
from src.predictions.strategy import load_strategy, save_strategy

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / "src" / "dashboard" / "views" / "predictions.py"
SRC_STRATEGY = Path("experiments/strategies/adapt_zscore/v1/strategy.json")
KEY = "syn/s1.csv"


@pytest.fixture
def strategy():
    if not SRC_STRATEGY.exists():
        pytest.skip("adapt_zscore v1 is not saved")
    return replace(load_strategy(SRC_STRATEGY), min_rows=500)


def _root(tmp_path, labelled=False, step="5min", n=2500):
    idx = pd.date_range("2014-04-01", periods=n, freq=step)
    rng = np.random.default_rng(0)
    v = 50 + 5 * np.sin(np.arange(n) / 50) + rng.normal(0, 0.5, n)
    v[int(n * 0.7):int(n * 0.7) + 20] += 40
    root = tmp_path / "nab"
    (root / "data" / "syn").mkdir(parents=True)
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False)
    if labelled:
        (root / "labels").mkdir()
        fmt = "%Y-%m-%d %H:%M:%S.000000"
        (root / "labels" / "combined_windows.json").write_text(json.dumps(
            {KEY: [[idx[1800].strftime(fmt), idx[1820].strftime(fmt)]]}))
    return root


def _app(tmp_path, strategy, root):
    base = tmp_path / "strategies"
    save_strategy(strategy, base)
    at = AppTest.from_file(VIEW, default_timeout=60)
    at.session_state["selection"] = {"dataset_id": "nab", "root": str(root), "key": KEY}
    at.session_state["pred_store_root"] = str(tmp_path / "p")
    at.session_state["pred_strategy_base"] = str(base)
    return at.run()


def _texts(at):
    return " ".join(str(e.value) for e in (*at.markdown, *at.warning, *at.error, *at.info))


# ---- pure helpers ----

def test_list_series_and_storm_hint(tmp_path):
    root = _root(tmp_path)
    assert list_series(root) == [KEY] and list_series(tmp_path / "nope") == []
    assert storm_warning({"alerts_per_day": ALERT_STORM_PER_DAY + 1}) is not None
    assert storm_warning({"alerts_per_day": 1.0}) is None and storm_warning({}) is None


# ---- page ----

def test_before_prediction_no_labels_or_windows_are_visible(tmp_path, strategy, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("labels were read")

    monkeypatch.setattr(gp, "labels_for_series", boom)
    monkeypatch.setattr("src.datasets.labels.labels_for_series", boom)
    at = _app(tmp_path, strategy, _root(tmp_path, labelled=True))
    assert not at.exception
    assert len(at.dataframe) == 0  # nothing but the selectors before a prediction exists
    assert "real anomaly" not in _texts(at).lower()


def test_success_shows_the_id_and_the_unvalidated_state(tmp_path, strategy):
    at = _app(tmp_path, strategy, _root(tmp_path))
    at.button(key="create_prediction").click().run()
    assert not at.exception and not at.error
    saved = PredictionStore(tmp_path / "p").list_predictions()
    assert len(saved) == 1 and saved[0].status == "completed"
    assert any(saved[0].prediction_id in c.value for c in at.code)
    assert "Not validated" in _texts(at)


def test_rerun_and_history_do_not_run_inference_again(tmp_path, strategy, monkeypatch):
    calls = {"n": 0}
    real = service.predict_series

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(service, "predict_series", counted)
    at = _app(tmp_path, strategy, _root(tmp_path))
    at.button(key="create_prediction").click().run()
    assert calls["n"] == 1
    at.run()
    at.run()
    assert calls["n"] == 1  # re-rendering only reads the saved files
    assert not at.exception and len(PredictionStore(tmp_path / "p").list_predictions()) == 1


def test_history_opens_a_saved_prediction_without_a_model(tmp_path, strategy, monkeypatch):
    root = _root(tmp_path)
    rec = predict_series(root, KEY, strategy, store=PredictionStore(tmp_path / "p"))

    def boom(*a, **k):
        raise AssertionError("inference must not run")

    monkeypatch.setattr(service, "fit_adapt", boom)
    monkeypatch.setattr(service, "predict_series", boom)
    at = _app(tmp_path, strategy, root)
    assert not at.exception and not at.error
    assert len(history_table(PredictionStore(tmp_path / "p"))) == 1
    assert any(rec.prediction_id in c.value for c in at.code)


def test_incompatible_series_shows_the_reason_and_saves_nothing(tmp_path, strategy):
    at = _app(tmp_path, strategy, _root(tmp_path, step="10min"))
    assert any("interval" in e.value for e in at.error)
    assert PredictionStore(tmp_path / "p").list_predictions() == []


def test_a_model_crash_is_shown_and_stored_as_failed(tmp_path, strategy, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(service, "fit_adapt", boom)
    at = _app(tmp_path, strategy, _root(tmp_path))
    at.button(key="create_prediction").click().run()
    assert any("model exploded" in e.value for e in at.error)
    saved = PredictionStore(tmp_path / "p").list_predictions()
    assert len(saved) == 1 and saved[0].status == "failed"