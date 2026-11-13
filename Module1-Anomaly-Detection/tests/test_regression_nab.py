from pathlib import Path

import pytest

from src.experiments.run_all import run_grid

pytestmark = pytest.mark.skipif(
    not Path("data/raw/NAB").exists() or not Path("experiments/chosen_config.yaml").exists(),
    reason="NAB data or chosen_config.yaml missing",
)

# Pooled VALIDATION numbers from run_all on 28 Oct 2026 (frozen config).
EXPECTED = {
    "zscore": {"n_windows": 6, "n_detected": 3, "n_alerts": 77, "f1": 0.266667},
    "iforest": {"n_windows": 6, "n_detected": 3, "n_alerts": 8, "f1": 0.555556},
    "lof": {"n_windows": 6, "n_detected": 2, "n_alerts": 66, "f1": 0.496124},
    "ocsvm": {"n_windows": 6, "n_detected": 3, "n_alerts": 222, "f1": 0.476415},
}


def test_val_numbers_unchanged():
    _, pooled = run_grid("val")
    got = pooled.set_index("model")
    for model, exp in EXPECTED.items():
        for key, val in exp.items():
            if key == "f1":
                assert got.loc[model, key] == pytest.approx(val, abs=1e-5), (model, key)
            else:
                assert int(got.loc[model, key]) == val, (model, key)