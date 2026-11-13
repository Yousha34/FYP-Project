import numpy as np
import pandas as pd
import pytest

from src.models.base import BaseDetector
from src.models.iforest import IForestDetector


def _data(n=400, seed=0, cols=("a", "b", "c")):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(5, 2, (n, len(cols))), columns=list(cols))


def test_interface_and_name():
    d = IForestDetector()
    assert isinstance(d, BaseDetector) and d.name == "iforest"
    assert d.fit(_data()) is d


def test_scaler_fitted_on_train_only():
    train, other = _data(seed=1), _data(seed=2) + 100  # very different distribution
    d = IForestDetector().fit(train)
    mean_before = d.scaler.mean_.copy()
    d.score(other)
    np.testing.assert_allclose(d.scaler.mean_, mean_before)  # score never refits
    np.testing.assert_allclose(d.scaler.mean_, train.mean().to_numpy())


def test_score_length_no_nan_and_before_fit():
    d = IForestDetector()
    with pytest.raises(RuntimeError):
        d.score(_data())
    sc = d.fit(_data()).score(_data(150, seed=3))
    assert len(sc) == 150 and np.isfinite(sc).all()


def test_same_seed_same_result():
    X, Y = _data(), _data(100, seed=5)
    a = IForestDetector(seed=7).fit(X).score(Y)
    b = IForestDetector(seed=7).fit(X).score(Y)
    np.testing.assert_array_equal(a, b)


def test_outlier_scores_higher_than_normal():
    train = _data()
    d = IForestDetector().fit(train)
    test = _data(50, seed=9)
    test.iloc[0] = [60.0, 60.0, 60.0]
    sc = d.score(test)
    assert sc[0] == sc.max() and sc[0] > np.median(sc[1:])


def test_column_order_enforced():
    train = _data()
    d = IForestDetector().fit(train)
    Y = _data(60, seed=4)
    np.testing.assert_array_equal(d.score(Y), d.score(Y[["c", "a", "b"]]))