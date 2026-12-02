"""Global and per-purpose seeding.

All randomness in the project lives on the Python side (technical plan §1). Two rules:

* ``seed_everything`` makes a training/evaluation process reproducible (python, numpy, torch);
* data generation never uses global state: every random draw comes from a generator derived
  from ``(seed, *keys)`` with :func:`rng_for`, so a value does not depend on the order or number
  of other draws (e.g. design point 7's noise is the same whether 10 or 1000 points exist).
"""

from __future__ import annotations

import os
import random

import numpy as np


def rng_for(seed: int, *keys: int) -> np.random.Generator:
    """An independent generator for ``(seed, *keys)`` (NumPy SeedSequence entropy pooling)."""
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def seed_everything(seed: int, deterministic_torch: bool = True) -> np.random.Generator:
    """Seeds python, numpy and torch; optionally makes torch use deterministic kernels.

    Returns a NumPy generator for the caller's own draws. ``PYTHONHASHSEED`` only takes effect
    for new interpreters, so it is set for child processes.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)  # noqa: NPY002 - legacy global state, seeded for third-party code
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a dependency; keep seeding usable without it
        return np.random.default_rng(seed)
    torch.manual_seed(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return np.random.default_rng(seed)
