"""Evaluation metrics for emulator predictions (WP5; requirements §6.2).

All functions take NumPy arrays in physical units and return per-row values or scalars.

Task A predictions are equal-weight Gaussian mixtures with ``mean`` and ``var`` of shape
``(N, M, D)`` (``M = 1`` for single-Gaussian models) and targets ``y`` of shape ``(N, D)``.
Task B predictions are categorical ``probs`` of shape ``(N, C)`` over ``pins_down`` 0..C-1.

Calibration conventions:

* **PIT** ``u = F(y)``, the predictive CDF at the observation. A calibrated predictor gives
  ``u ~ U(0, 1)``.
* **Central coverage** at level ``p``: the fraction of rows inside the central ``p`` interval,
  i.e. ``|u - 1/2| <= p/2``. This needs no mixture quantiles.
* **Regression ECE** (Kuleshov et al., 2018, one-sided quantile form):
  ``mean_j |mean_i 1[u_i <= p_j] - p_j|`` over ``p_j = 0.05, 0.10, ..., 0.95``.
* **Binary ECE** (strike): ``sum_b (n_b / N) |mean(y)_b - mean(p)_b|`` over equal-width bins.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

COVERAGE_LEVELS = (0.5, 0.8, 0.9, 0.95)
ECE_LEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2)


# ── Task A: Gaussian mixtures ────────────────────────────────────────────────


def mixture_moments(mean: np.ndarray, var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mixture mean and total variance, ``(N, D)`` each."""
    mu = mean.mean(axis=1)
    return mu, (var + mean**2).mean(axis=1) - mu**2


def mixture_cdf(mean: np.ndarray, var: np.ndarray, y: np.ndarray) -> np.ndarray:
    """PIT ``F(y) = (1/M) sum_m Phi((y - mu_m) / s_m)``, ``(N, D)``."""
    return norm.cdf((y[:, None, :] - mean) / np.sqrt(var)).mean(axis=1)


def mixture_nll(mean: np.ndarray, var: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row ``-log (1/M) sum_m N(y; mu_m, s_m^2)``, ``(N, D)``."""
    logp = -0.5 * (np.log(2 * np.pi * var) + (y[:, None, :] - mean) ** 2 / var)
    return -(logsumexp(logp, axis=1) - math.log(mean.shape[1]))


def _expected_abs_normal(mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    """``E|X|`` for ``X ~ N(mu, var)``: ``2 s phi(mu/s) + mu (2 Phi(mu/s) - 1)``."""
    s = np.sqrt(var)
    z = mu / s
    return 2 * s * norm.pdf(z) + mu * (2 * norm.cdf(z) - 1)


def mixture_crps(mean: np.ndarray, var: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row mixture CRPS ``E|X - y| - (1/2) E|X - X'|`` in closed form, ``(N, D)``."""
    first = _expected_abs_normal(y[:, None, :] - mean, var).mean(axis=1)
    diff = mean[:, :, None, :] - mean[:, None, :, :]
    vsum = var[:, :, None, :] + var[:, None, :, :]
    second = _expected_abs_normal(diff, vsum).mean(axis=(1, 2)) / 2
    return first - second


def central_coverage(pit: np.ndarray, level: float) -> np.ndarray:
    """Fraction of rows inside the central ``level`` interval, per column."""
    return (np.abs(pit - 0.5) <= level / 2).mean(axis=0)


def pit_ece(pit: np.ndarray, levels: np.ndarray = ECE_LEVELS) -> np.ndarray:
    """One-sided regression ECE per column: ``mean_j |P(u <= p_j) - p_j|``."""
    emp = (pit[:, :, None] <= levels[None, None, :]).mean(axis=0)
    return np.abs(emp - levels[None, :]).mean(axis=1)


def binned_coverage(pit: np.ndarray, key: np.ndarray, level: float = 0.9, n_bins: int = 3) -> np.ndarray:
    """Central coverage within quantile bins of ``key`` (per column), shape ``(n_bins, D)``.

    ``key`` is ``(N, D)``; rows are ranked by ``key`` per column and cut into ``n_bins`` groups of
    (near-)equal size, so ties are split by order rather than producing empty bins.
    """
    n, d = pit.shape
    out = np.full((n_bins, d), np.nan)
    for j in range(d):
        order = np.argsort(key[:, j], kind="stable")
        for b, idx in enumerate(np.array_split(order, n_bins)):
            if len(idx):
                out[b, j] = (np.abs(pit[idx, j] - 0.5) <= level / 2).mean()
    return out


def design_std(y: np.ndarray, design_id: np.ndarray) -> np.ndarray:
    """Per-row empirical std of ``y`` over the repeats of its design point (ddof 1; NaN if one)."""
    out = np.full_like(y, np.nan, dtype=np.float64)
    for g in np.unique(design_id):
        idx = design_id == g
        if idx.sum() > 1:
            out[idx] = y[idx].std(axis=0, ddof=1)
    return out


def loo_design_std(y: np.ndarray, design_id: np.ndarray) -> np.ndarray:
    """Per-row std of the *other* repeats of its design point (ddof 1; NaN with fewer than 3 rows).

    Use this, not :func:`design_std`, to bin coverage by noise level: the in-sample std is computed
    from the same observations whose coverage is measured, so rows in high-std designs are
    selected for large residuals and even a calibrated predictor looks under-covered there.
    Leaving the row out makes the bin key independent of that row's residual.
    """
    out = np.full_like(y, np.nan, dtype=np.float64)
    for g in np.unique(design_id):
        idx = np.flatnonzero(design_id == g)
        if len(idx) < 3:
            continue
        for i in idx:
            out[i] = y[idx[idx != i]].std(axis=0, ddof=1)
    return out


def regression_metrics(mean: np.ndarray, var: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-column task-A summary: accuracy, proper scores, calibration and sharpness."""
    mu, total_var = mixture_moments(mean, var)
    pit = mixture_cdf(mean, var, y)
    err = mu - y
    out = {
        "rmse": np.sqrt((err**2).mean(axis=0)),
        "mae": np.abs(err).mean(axis=0),
        "nll": mixture_nll(mean, var, y).mean(axis=0),
        "crps": mixture_crps(mean, var, y).mean(axis=0),
        "mean_std": np.sqrt(total_var).mean(axis=0),
        "pit_ece": pit_ece(pit),
    }
    for level in COVERAGE_LEVELS:
        out[f"cov{round(level * 100)}"] = central_coverage(pit, level)
    return out


# ── Task B: categorical pinfall ──────────────────────────────────────────────


def log_score(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row negative log probability of the observed class."""
    return -np.log(probs[np.arange(len(y)), y])


def rps(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row ranked probability score ``(1/(C-1)) sum_c (F_c - 1[y <= c])^2``, ``c < C-1``."""
    cum = probs.cumsum(axis=1)[:, :-1]
    ind = y[:, None] <= np.arange(probs.shape[1] - 1)[None, :]
    return ((cum - ind) ** 2).mean(axis=1)


def entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-300, None)
    return -(probs * np.log(p)).sum(axis=1)


def predictive_median(probs: np.ndarray) -> np.ndarray:
    """Smallest class with ``F_c >= 1/2``."""
    return (probs.cumsum(axis=1) < 0.5).sum(axis=1)


def reliability_bins(
    p: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-width bins on [0, 1]: ``(count, mean p, observed frequency)`` per bin (NaN if empty)."""
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    count = np.bincount(b, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.bincount(b, weights=p, minlength=n_bins) / count
        freq = np.bincount(b, weights=y.astype(np.float64), minlength=n_bins) / count
    return count, mean_p, freq


def binary_ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    count, mean_p, freq = reliability_bins(p, y, n_bins)
    nz = count > 0
    return float((count[nz] / count.sum() * np.abs(freq[nz] - mean_p[nz])).sum())


def kl_empirical(probs: np.ndarray, y: np.ndarray, design_id: np.ndarray) -> np.ndarray:
    """Per design point ``KL(p_emp || q)``: ``p_emp`` from its repeats, ``q`` the mean prediction.

    With k = 10 repeats ``p_emp`` is noisy, so the value has a positive finite-sample bias that is
    the same for every model; compare models on it, do not read it as an absolute distance.
    """
    c = probs.shape[1]
    out = []
    for g in np.unique(design_id):
        idx = design_id == g
        emp = np.bincount(y[idx], minlength=c) / idx.sum()
        q = probs[idx].mean(axis=0)
        nz = emp > 0
        out.append(float((emp[nz] * np.log(emp[nz] / q[nz])).sum()))
    return np.asarray(out)


def categorical_metrics(probs: np.ndarray, y: np.ndarray, design_id: np.ndarray) -> dict[str, float]:
    """Task-B summary: accuracy, proper scores, strike calibration, sharpness, repeat check."""
    y = np.asarray(y, dtype=np.int64)
    p_strike = probs[:, -1]
    strike = (y == probs.shape[1] - 1).astype(np.float64)
    return {
        "log_score": float(log_score(probs, y).mean()),
        "rps": float(rps(probs, y).mean()),
        "mode_acc": float((probs.argmax(axis=1) == y).mean()),
        "mae_median": float(np.abs(predictive_median(probs) - y).mean()),
        "entropy": float(entropy(probs).mean()),
        "strike_brier": float(((p_strike - strike) ** 2).mean()),
        "strike_ece": binary_ece(p_strike, strike),
        "strike_rate": float(strike.mean()),
        "p_strike_mean": float(p_strike.mean()),
        "p_strike_max": float(p_strike.max()),
        "kl_emp": float(kl_empirical(probs, y, design_id).mean()),
    }
