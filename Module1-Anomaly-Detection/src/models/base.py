from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class BaseDetector(ABC):
    """Common interface for all detectors (zscore, iforest, lof, ocsvm)."""

    name: str

    @abstractmethod
    def fit(self, X_train) -> BaseDetector:
        """Learn from training data only. Returns self."""

    @abstractmethod
    def score(self, X) -> np.ndarray:
        """Higher = more abnormal. Same length as X. NaN = not scorable (skip, never alert)."""


class ScaledDetector(BaseDetector):
    """sklearn detector with its own StandardScaler.

    The scaler lives INSIDE the detector: fit() fits scaler and model on train only,
    score() only transforms. So val/test can never leak into the scaler.
    Subclasses implement _make_model(). score = -model.score_samples (sklearn: higher = more normal).
    DataFrame input: column names/order are remembered at fit and enforced at score.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.columns_: list[str] | None = None

    @abstractmethod
    def _make_model(self):
        """Return an unfitted sklearn estimator with score_samples()."""

    def _array(self, X, fitting: bool) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if fitting:
                self.columns_ = list(X.columns)
            elif self.columns_ is not None:
                X = X[self.columns_]
            return X.to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def fit(self, X_train) -> ScaledDetector:
        Xs = self.scaler.fit_transform(self._array(X_train, fitting=True))
        self.model = self._make_model()
        self.model.fit(Xs)
        return self

    def score(self, X) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() before score()")
        Xs = self.scaler.transform(self._array(X, fitting=False))
        return -self.model.score_samples(Xs)