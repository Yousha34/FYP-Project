import numpy as np
import pandas as pd
import pytest

from src.models.base import BaseDetector
from src.models.lof import LOFDetector
from src.models.ocsvm import OCSVMDetector

MODELS = [LOFDetector, OCSVMDetector]


def _data(n=300, seed=0, cols=("a", "b", "c")):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(5, 2, (n, len(cols))), columns=list(cols))


@pytest.mark.parametrize("cls", MODELS)
def test_interface_length_no_nan_and_before_fit(cls):
    d = cls()
    assert isinstance(d, BaseDetector) and d.name in ("lof", "ocsvm")
    with pytest.raises(RuntimeError):
        d.score(_data())
    assert d.fit(_data()) is d
    sc = d.score(_data(120, seed=3))
    assert len(sc) == 120 and np.isfinite(sc).all()


@pytest.mark.parametrize("cls", MODELS)
def test_scaler_train_only_and_deterministic(cls):
    train, other = _data(seed=1), _data(seed=2) + 100
    a = cls().fit(train)
    mean_before = a.scaler.mean_.copy()
    s1 = a.score(other)
    np.testing.assert_allclose(a.scaler.mean_, mean_before)
    np.testing.assert_allclose(a.scaler.mean_, train.mean().to_numpy())
    np.testing.assert_array_equal(s1, cls().fit(train).score(other))


@pytest.mark.parametrize("cls", MODELS)
def test_outlier_scores_higher_than_normal(cls):
    d = cls().fit(_data())
    test = _data(50, seed=9)
    test.iloc[0] = [60.0, 60.0, 60.0]
    sc = d.score(test)
    assert sc[0] == sc.max() and sc[0] > np.median(sc[1:])


def test_ocsvm_subsample_even_and_time_ordered():
    X = pd.DataFrame({"a": np.arange(1000.0), "b": np.arange(1000.0) % 7})
    d = OCSVMDetector(max_train=100).fit(X)
    assert d.n_train_used == 100
    assert OCSVMDetector().fit(X.iloc[:50]).n_train_used == 50  # no subsample when small
    # scaler mean from the subsample spans the whole range, not just the first rows
    assert d.scaler.mean_[0] == pytest.approx(499.5, abs=10)