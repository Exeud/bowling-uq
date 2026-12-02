"""M0 marginal baseline: train-set Gaussian moments or smoothed empirical pinfall frequencies."""

from __future__ import annotations

import time

import numpy as np

from bowling_uq import data
from bowling_uq.models.base import Categorical, Emulator, GaussianMixture


class M0(Emulator):
    """Input-independent marginal emulator."""

    name = "m0"
    tasks = ("A", "B")
    DEFAULTS = {"alpha": 0.5}

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int) -> dict:
        start = time.perf_counter()
        self.x_norm = data.Normaliser.fit(X)
        if self.task == "A":
            self.y_norm = data.Normaliser.fit(y)
            z = self.y_norm.transform(y)
            mean_z = z.mean(axis=0)
            var_z = z.var(axis=0)
            self.mean_ = mean_z * self.y_norm.std + self.y_norm.mean
            self.var_ = np.maximum(var_z * self.y_norm.std**2, 1e-12)
            n_params = 2 * len(self.mean_)
        else:
            counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=11).astype(np.float64)
            alpha = float(self.hparams["alpha"])
            self.probs_ = (counts + alpha) / (counts.sum() + alpha * len(counts))
            n_params = len(self.probs_)
        return {"train_s": time.perf_counter() - start, "epochs": 0, "n_params": n_params, "history": []}

    def predict(self, X: np.ndarray) -> GaussianMixture | Categorical:
        n = len(X)
        if self.task == "A":
            mean = np.broadcast_to(self.mean_, (n, 1, len(self.mean_))).copy()
            var = np.broadcast_to(self.var_, (n, 1, len(self.var_))).copy()
            return GaussianMixture(mean, var)
        return Categorical(np.broadcast_to(self.probs_, (n, len(self.probs_))).copy())
