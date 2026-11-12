import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard.predictions_logic import evaluation_kind, metric_rows
from src.predictions import evaluation as evmod
from src.predictions.evaluation import NAB_LABELS, labels_fingerprint
from src.predictions.store import PredictionStore
from src.predictions.strategy import load_strategy, save_strategy
from src.predictions.types import EvaluationRecord, new_id, now_iso

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / "src" / "dashboard" / "views" / "predictions.py"
SRC_STRATEGY = Path("experiments/strategies/adapt_zscore/v1/strategy.json")
KEY = "syn/s1.csv"
N = 2500
IDX = pd.date_range("2014-04-01", periods=N, freq="5min")
FMT = "%Y-%m-%d %H:%M:%S.000000"


@pytest.fixture
def strategy():
    if not SRC_STRATEGY.exists():
        pytest.skip("adapt_zscore v1 is not saved")
    return replace(load_strategy(SRC_STRATEGY), min_rows=500)


def _labels(root, windows):
    """windows: list of (row_a, row_b); None = no labels file at all."""
    lab = root / "labels"
    if windows is None:
        return
    lab.mkdir(exist_ok=True)
    data = {KEY: [[IDX[a].strftime(FMT), IDX[b].strftime(FMT)] for a, b in windows]}
    (lab / "combined_windows.json").write_text(json.dumps(data))


def _root(tmp_path, windows=None):
    rng = np.random.default_rng(0)
    v = 50 + 5 * np.sin(np.arange(N) / 50) + rng.normal(0, 0.5, N)
    v[int(N * 0.7):int(N * 0.7) + 20] += 40
    root = tmp_path / "nab"
    (root / "data" / "syn").mkdir(parents=True)
    pd.DataFrame({"timestamp": IDX.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False)
    _labels(root, windows)
    return root


def _predicted(tmp_path, strategy, root):
    base = tmp_path / "strategies"
    save_strategy(strategy, base)
    at = AppTest.from_file(VIEW, default_timeout=60)
    at.session_state["selection"] = {"dataset_id": "nab", "root": str(root), "key": KEY}
    at.session_state["pred_store_root"] = str(tmp_path / "p")
    at.session_state["pred_strategy_base"] = str(base)
    at.run()
    at.button(key="create_prediction").click().run()
    return at


def _store(tmp_path):
    return PredictionStore(tmp_path / "p")


def _tables_text(at):
    return " ".join(df.value.to_string() for df in at.dataframe)


# ---- pure helpers ----

def _ev(**kw):
    base = {"evaluation_id": new_id("eval"), "prediction_id": new_id("pred"),
            "label_source": NAB_LABELS, "labels_sha256": "a" * 64, "labelled": True,
            "evaluated_at": now_iso(), "metrics": {"n_windows": 2, "recall": None, "f1": 0.5}}
    base.update(kw)
    return EvaluationRecord(**base)


def test_unmeasured_values_are_undefined_not_zero():
    rows = metric_rows(_ev()).set_index("measure")["value"]
    assert rows["recall"] == "undefined" and rows["F1"] == "0.500"


def test_evaluation_kinds():
    assert evaluation_kind(_ev(labelled=False, label_source="none", labels_sha256=None,
                               metrics={"n_alerts": 1})) == "unlabelled"
    assert evaluation_kind(_ev(labels_sha256=labels_fingerprint([]),
                               metrics={"n_windows": 0})) == "labelled_empty"
    assert evaluation_kind(_ev(metrics={"n_windows": 0})) == "labelled_none_in_period"
    assert evaluation_kind(_ev()) == "labelled"


# ---- page ----

def test_labelled_evaluation_is_shown_with_provenance(tmp_path, strategy):
    root = _root(tmp_path, [(1745, 1775)])
    at = _predicted(tmp_path, strategy, root)
    at.button(key="new_attach").click().run()
    assert not at.exception and not at.error
    evs = _store(tmp_path).list_evaluations(_store(tmp_path).list_predictions()[0].prediction_id)
    assert len(evs) == 1 and evs[0].labelled and evs[0].label_source == NAB_LABELS
    assert any(evs[0].evaluation_id in c.value for c in at.code)
    text = _tables_text(at)
    assert NAB_LABELS in text and evs[0].labels_sha256 in text and "recall" in text


def test_unlabelled_state_shows_not_validated_and_no_accuracy(tmp_path, strategy):
    at = _predicted(tmp_path, strategy, _root(tmp_path, None))  # no labels file
    at.button(key="new_attach").click().run()
    assert not at.exception and not at.error
    pid = _store(tmp_path).list_predictions()[0].prediction_id
    ev = _store(tmp_path).list_evaluations(pid)[0]
    assert not ev.labelled
    assert any("Not validated: no labels" in w.value for w in at.warning)
    assert "precision" not in _tables_text(at) and "recall" not in _tables_text(at)


def test_labelled_but_empty_is_explained_and_recall_is_undefined(tmp_path, strategy):
    at = _predicted(tmp_path, strategy, _root(tmp_path, []))  # labelled, zero anomalies
    at.button(key="new_attach").click().run()
    assert not at.exception and not at.error
    assert any("no real anomaly windows" in i.value for i in at.info)
    assert "undefined" in _tables_text(at)


def test_a_failed_evaluation_is_shown_and_saves_nothing(tmp_path, strategy, monkeypatch):
    at = _predicted(tmp_path, strategy, _root(tmp_path, [(1745, 1775)]))

    def boom(*a, **k):
        raise RuntimeError("labels exploded")

    monkeypatch.setattr(evmod, "evaluate_from_nab", boom)
    at.button(key="new_attach").click().run()
    assert any("labels exploded" in e.value for e in at.error)
    pid = _store(tmp_path).list_predictions()[0].prediction_id
    assert _store(tmp_path).list_evaluations(pid) == []


def test_new_labels_add_an_evaluation_and_leave_the_old_one_untouched(tmp_path, strategy):
    root = _root(tmp_path, [(1745, 1775)])
    at = _predicted(tmp_path, strategy, root)
    at.button(key="new_attach").click().run()
    store = _store(tmp_path)
    pid = store.list_predictions()[0].prediction_id
    first = store.list_evaluations(pid)[0]
    first_file = tmp_path / "p" / pid / "evaluations" / f"{first.evaluation_id}.json"
    before = first_file.read_bytes()
    _labels(root, [(1300, 1310)])  # the labels changed
    at.button(key="new_attach").click().run()
    assert not at.exception and not at.error
    assert len(store.list_evaluations(pid)) == 2
    assert first_file.read_bytes() == before
    at.button(key="new_attach").click().run()  # same labels again: no third evaluation
    assert len(store.list_evaluations(pid)) == 2