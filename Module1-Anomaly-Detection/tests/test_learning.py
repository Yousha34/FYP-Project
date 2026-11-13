import json

import numpy as np
import pandas as pd
import pytest

from src.learning.registry import list_versions, load_champion, read_active, read_meta
from src.learning.rounds import (
    BAND,
    gate_decision,
    list_runs,
    prepare_series,
    read_run,
    run_learning,
)

N = 2000  # learning part = first 1600 rows -> 5 chunks of 320; rows 1600+ are the test part
T0 = pd.Timestamp("2014-01-01", tz="UTC")
WINS = [(400, 420), (700, 720), (1000, 1020), (1300, 1320), (1700, 1720)]  # C2, C3, C4, C5, test
PARAMS = {"n_estimators": 50}
KEYS = ["syn/a.csv", "syn/b.csv"]


def _make_root(root, labelled=True, tweak=None):
    idx = pd.date_range(T0, periods=N, freq="5min")
    (root / "data" / "syn").mkdir(parents=True)
    (root / "labels").mkdir()
    fmt = "%Y-%m-%d %H:%M:%S.000000"
    labels = {}
    for i, key in enumerate(KEYS):
        rng = np.random.default_rng(i)
        v = 10 + 2 * np.sin(2 * np.pi * np.arange(N) / 288) + rng.normal(0, 0.3, N)
        for s, e in WINS:
            v[s : e + 1] += 8
        if tweak:
            v = tweak(v)
        pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
            root / "data" / key, index=False)
        labels[key] = [[idx[s].strftime(fmt), idx[e].strftime(fmt)] for s, e in WINS]
    (root / "labels" / "combined_windows.json").write_text(json.dumps(labels if labelled else {}))
    return root


def _tweak_test_part(v):
    v = v.copy()
    v[1600:] += 100
    return v


def _tweak_last_chunk(v):
    v = v.copy()
    v[1280:1600] += 50
    return v


def _run(root, base, model="iforest", params=PARAMS):
    return run_learning(root, KEYS, model, params, 99.0, dataset_id="syn", base=base)


def _lab(f1, fa, n_windows=2):
    return {"n_windows": n_windows, "f1": f1, "false_alarms_per_day": fa}


def test_gate_decision_labelled_rules():
    assert gate_decision(_lab(0.5, 1.0), _lab(0.5, 1.0), True)[0] is True  # equal is fine
    assert gate_decision(_lab(0.5, 1.0), _lab(0.6, 1.1), True)[0] is True  # within +10%
    assert gate_decision(_lab(0.5, 1.0), _lab(0.4, 0.5), True)[0] is False  # F1 worse
    assert gate_decision(_lab(0.5, 1.0), _lab(0.9, 1.2), True)[0] is False  # too many FA
    ok, why = gate_decision(_lab(0.5, 1.0, n_windows=0), _lab(0.9, 0.0, n_windows=0), True)
    assert ok is False and "no real windows" in why
    assert gate_decision(_lab(float("nan"), 0.0), _lab(0.3, 0.0), True)[0] is True  # NaN = 0
    assert gate_decision(_lab(0.0, 0.0), _lab(0.3, 0.2), True)[0] is False  # champion had 0 FA


def test_gate_decision_unlabelled_band_and_alerts():
    champ = {"alerts_per_day": 2.0, "flagged_rate": 0.01}
    good = {"alerts_per_day": 2.1, "flagged_rate": 0.01}
    ok, why = gate_decision(champ, good, False)
    assert ok is True and "UNVERIFIED" in why
    assert gate_decision(champ, {**good, "flagged_rate": BAND[1] + 0.01}, False)[0] is False
    assert gate_decision(champ, {**good, "flagged_rate": BAND[0] / 10}, False)[0] is False
    assert gate_decision(champ, {**good, "alerts_per_day": 3.0}, False)[0] is False
    assert gate_decision(champ, {**good, "flagged_rate": float("nan")}, False)[0] is False


def test_prepare_series_uses_only_first_80_percent(tmp_path):
    sd = prepare_series(_make_root(tmp_path / "a"), KEYS[0])
    assert len(sd["dev"]) == 1600 and sd["edges"] == [0, 320, 640, 960, 1280, 1600]
    assert sd["dev"].index[-1] == T0 + pd.Timedelta(minutes=5 * 1599)  # test rows are gone
    assert sd["feats"].index.max() <= sd["dev"].index[-1]


def test_run_structure_order_and_registry(tmp_path):
    out = _run(_make_root(tmp_path / "a"), tmp_path / "learn")
    h = out["history"]
    assert h["round"].tolist() == [1, 2, 3]
    assert h.loc[0, "decision"] == "initial"
    assert h["decision"].iloc[1:].isin(["accepted", "rejected"]).all()
    assert (h["champion_version"] <= h["round"]).all() and h.loc[0, "champion_version"] == 1
    assert h[["gate_champion_f1", "gate_challenger_f1"]].iloc[0].isna().all()  # no gate in round 1
    # time order: training ends before the gate chunk, gate before the report chunk
    assert (h["train_end"] < h["gate_start"]).all() and (h["gate_end"] < h["report_start"]).all()
    assert h["gate_chunk"].tolist() == ["C2", "C3", "C4"]
    assert h["report_chunk"].tolist() == ["C3", "C4", "C5"]
    assert (h["labelled_series"] == 2).all() and (h["windows"] == 2).all()  # 1 window x 2 series
    assert (h["caught"] + h["missed"] == h["windows"]).all()

    run_dir = out["run_dir"]
    assert list_versions(run_dir) == [1, 2, 3] and read_active(run_dir) == h["champion_version"].iloc[-1]
    assert read_meta(run_dir, 2)["trained_on_chunks"] == "C1-C2"
    sd = prepare_series(tmp_path / "a", KEYS[0])
    model = load_champion(run_dir, KEYS[0])
    assert len(model.score(sd["feats"].iloc[:50])) == 50

    config, hist_csv, detail = read_run(out["run_id"], tmp_path / "learn")
    assert config["series"] == KEYS and len(hist_csv) == 3 and len(detail["rounds"]) == 3
    assert [c["run_id"] for c in list_runs(tmp_path / "learn")] == [out["run_id"]]


def test_test_part_never_influences_anything(tmp_path):
    a = _run(_make_root(tmp_path / "a"), tmp_path / "la")["history"]
    b = _run(_make_root(tmp_path / "b", tweak=_tweak_test_part), tmp_path / "lb")["history"]
    pd.testing.assert_frame_equal(a, b)  # rows 1600+ were changed: nothing may differ


def test_last_chunk_cannot_change_earlier_rounds(tmp_path):
    a = _run(_make_root(tmp_path / "a"), tmp_path / "la")["history"]
    b = _run(_make_root(tmp_path / "b", tweak=_tweak_last_chunk), tmp_path / "lb")["history"]
    # chunk C5 is first used in round 3 (report); rounds 1 and 2 must be identical
    pd.testing.assert_frame_equal(a.iloc[:2], b.iloc[:2])


def test_unlabelled_run_has_no_accuracy(tmp_path):
    out = _run(_make_root(tmp_path / "u", labelled=False), tmp_path / "learn")
    h = out["history"]
    assert (h["labelled_series"] == 0).all() and (h["unlabelled_series"] == 2).all()
    assert h[["windows", "f1", "precision", "recall", "false_alarms"]].isna().all().all()
    assert h["decision"].iloc[1:].isin(["accepted", "rejected"]).all()
    assert all("UNVERIFIED" in r for r in h["reason"].iloc[1:])


def test_other_models_and_bad_input(tmp_path):
    root = _make_root(tmp_path / "a")
    out = run_learning(root, KEYS, "lof", {"n_neighbors": 10}, 99.0, dataset_id="syn",
                       base=tmp_path / "learn")
    assert len(out["history"]) == 3
    with pytest.raises(ValueError, match="no training step"):
        run_learning(root, KEYS, "zscore", {}, 99.0, base=tmp_path / "learn")
    with pytest.raises(ValueError):
        run_learning(root, [], "iforest", PARAMS, 99.0, base=tmp_path / "learn")
    with pytest.raises(ValueError):
        run_learning(root, [KEYS[0], KEYS[0]], "iforest", PARAMS, 99.0, base=tmp_path / "learn")