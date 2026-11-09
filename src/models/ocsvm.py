from __future__ import annotations

import numpy as np
from sklearn.svm import OneClassSVM

from src.models.base import ScaledDetector


class OCSVMDetector(ScaledDetector):
    """One-Class SVM (rbf). Starting values, not final (tuning in T17, validation only).

    max_train: if set and train has more rows, fit on evenly spaced rows in time order
    (documented sub-sampling for speed; scaler is fitted on the same subsample).
    The number of rows actually used is kept in n_train_used.
    """

    name = "ocsvm"

    def __init__(self, nu: float = 0.02, gamma: str | float = "scale", max_train: int | None = None):
        super().__init__()
        self.nu = nu
        self.gamma = gamma
        self.max_train = max_train
        self.n_train_used: int | None = None

    def _make_model(self):
        return OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma)

    def fit(self, X_train) -> OCSVMDetector:
        n = len(X_train)
        if self.max_train is not None and n > self.max_train:
            pos = np.linspace(0, n - 1, self.max_train).round().astype(int)
            X_train = X_train.iloc[pos] if hasattr(X_train, "iloc") else np.asarray(X_train)[pos]
        self.n_train_used = len(X_train)
        return super().fit(X_train)