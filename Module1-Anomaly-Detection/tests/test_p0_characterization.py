"""P0-T1: pin CURRENT behaviour (not desired behaviour).
If a test here fails after a deliberate fix, update it and note why in PROGRESS.md."""
import json

import numpy as np
import pandas as pd
import pytest

from src.pipeline import run_one
from src.scoring.alerts import build_alerts

T0 = pd.Timestamp("2014-01-01", tz="UTC")


# 2) Alert rules are step/minute based, not interval-aware (current behaviour)
def _always_above(freq, n=10):
    idx = pd.date_range(T0, periods=n, freq=freq)
    return pd.Series(1.2, index=idx)


def test_cooldown_has_no_effect_on_hourly_data():
    a5 = build_alerts(_always_above("5min"), threshold=1.0)
    a60 = build_alerts(_always_above("60min"), threshold=1.0)
    # persistent from row 2 on: 8 rows. 5-min: cooldown keeps rows 2, 5, 8.
    assert len(a5) == 3
    # hourly: every step is >= 15 min apart, so cooldown removes nothing
    assert len(a60) == 8


def test_severity_jumps_to_high_after_one_hourly_step():
    a60 = build_alerts(_always_above("60min"), threshold=1.0)
    assert a60["severity"].tolist() == ["Low"] + ["High"] * 7


# 3) Hourly series end-to-end through run_one (all four detectors)
KEY = "syn/h.csv"
N = 2000
WINS = [(400, 430), (1300, 1330), (1700, 1730)]


def _make_hourly(root):
    idx = pd.date_range(T0, periods=N, freq="1h")
    rng = np.random.default_rng(0)
    v = 10 + 2 * np.sin(2 * np.pi * np.arange(N) / 24) + rng.normal(0, 0.3, N)
    for s, e in WINS:
        v[s : e + 1] += 8
    (root / "data" / "syn").mkdir(parents=True)
    (root / "labels").mkdir()
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": v}).to_csv(
        root / "data" / KEY, index=False
    )
    wj = [[idx[s].strftime("%Y-%m-%d %H:%M:%S.000000"), idx[e].strftime("%Y-%m-%d %H:%M:%S.000000")]
          for s, e in WINS]
    (root / "labels" / "combined_windows.json").write_text(json.dumps({KEY: wj}))
    return root


@pytest.mark.parametrize("model", ["zscore", "iforest", "lof", "ocsvm"])
def test_hourly_series_runs_end_to_end(tmp_path, model):
    root = _make_hourly(tmp_path / "h")
    r = run_one(KEY, model, root=root)
    assert r["part"] == "val"
    assert r["metrics"]["n_windows"] == 1
    assert np.isfinite(r["threshold"])
    assert list(r["alerts"].columns) == ["time", "score", "severity"]