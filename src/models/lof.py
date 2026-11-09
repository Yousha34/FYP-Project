from __future__ import annotations

from sklearn.neighbors import LocalOutlierFactor

from src.models.base import ScaledDetector


class LOFDetector(ScaledDetector):
    """Local Outlier Factor. novelty=True is required to score new (val/test) data.
    Starting values, not final (tuning in T17, validation only). Deterministic (no seed)."""

    name = "lof"

    def __init__(self, n_neighbors: int = 20):
        super().__init__()
        self.n_neighbors = n_neighbors

    def _make_model(self):
        return LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)