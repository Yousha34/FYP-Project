from __future__ import annotations

from sklearn.ensemble import IsolationForest

from src.config import SEED
from src.models.base import ScaledDetector


class IForestDetector(ScaledDetector):
    """Isolation Forest. Starting values, not final (tuning in T17, validation only)."""

    name = "iforest"

    def __init__(self, n_estimators: int = 200, seed: int = SEED):
        super().__init__()
        self.n_estimators = n_estimators
        self.seed = seed

    def _make_model(self):
        return IsolationForest(n_estimators=self.n_estimators, random_state=self.seed)