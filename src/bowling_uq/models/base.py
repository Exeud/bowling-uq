"""Prediction containers and the emulator interface (WP4).

Task A predicts a Gaussian mixture in physical units for ``(entry_x, entry_angle)``; task B
predicts a categorical distribution over the eleven ``pins_down`` classes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class GaussianMixture:
    """Task-A prediction in physical units: equal-weight components, ``(N, M, D)``."""

    mean: np.ndarray
    var: np.ndarray

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Mixture mean and total variance ``mean_m(var_m + mean_m^2) - mean^2``."""
        mean = self.mean.mean(axis=1)
        second = (self.var + self.mean**2).mean(axis=1)
        return mean, second - mean**2


@dataclass
class Categorical:
    """Task-B prediction: row-normalised probabilities over classes 0..10."""

    probs: np.ndarray

    def p_strike(self) -> np.ndarray:
        return self.probs[:, 10]


class Emulator(ABC):
    """Base interface for config-selected emulators."""

    name: str
    tasks: tuple[str, ...]
    DEFAULTS: dict[str, Any] = {}

    def __init__(self, task: str, **hparams: Any):
        if task not in self.tasks:
            raise ValueError(f"{self.name} does not support task {task!r}")
        unknown = set(hparams) - set(self.DEFAULTS)
        if unknown:
            raise ValueError(f"{self.name}: unknown hparam(s) {sorted(unknown)}")
        self.task = task
        self.hparams = {**self.DEFAULTS, **hparams}

    @abstractmethod
    def fit(
        self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int
    ) -> dict[str, Any]:
        """Fit on train data with validation early stopping; return training metadata."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> GaussianMixture | Categorical:
        """Predict physical-unit outcome distributions for rows of ``X``."""
