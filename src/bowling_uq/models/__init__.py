"""Model registry for WP4 emulators."""

from __future__ import annotations

from typing import Any

from bowling_uq.models.base import Categorical, Emulator, GaussianMixture
from bowling_uq.models.m0_marginal import M0
from bowling_uq.models.m2_mlp import M2
from bowling_uq.models.m3_gp import M3
from bowling_uq.models.m5_ensemble import M5

MODELS = {"m0": M0, "m2": M2, "m5": M5, "m3": M3}


def make_model(name: str, task: str, **hparams: Any) -> Emulator:
    """Construct a registered model, raising ``ValueError`` for an unknown model name."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}")
    return MODELS[name](task, **hparams)


__all__ = ["MODELS", "Categorical", "Emulator", "GaussianMixture", "M0", "M2", "M3", "M5", "make_model"]
