"""Proper scoring rules and negative log-likelihoods for emulator training (WP4)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gaussian_nll(mean: torch.Tensor, var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    r"""Mean ``0.5 * (log(2 pi var) + (y - mean)^2 / var)`` over all elements."""
    return 0.5 * (math.log(2 * math.pi) + torch.log(var) + (y - mean).square() / var).mean()


def mixture_nll(means: torch.Tensor, vars: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    r"""Mean negative log equal-weight mixture density.

    ``means`` and ``vars`` are ``(N, M, D)`` and ``y`` is ``(N, D)``:

    ``-log[(1/M) sum_m N(y; mean_m, var_m)]``, averaged over rows and outputs.
    """
    z = y.unsqueeze(1)
    logp = -0.5 * (math.log(2 * math.pi) + torch.log(vars) + (z - means).square() / vars)
    nll = -torch.logsumexp(logp, dim=1) + math.log(means.shape[1])
    return nll.mean()


def _phi(z: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * z.square()) / math.sqrt(2 * math.pi)


def _cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1 + torch.erf(z / math.sqrt(2)))


def crps_gaussian(mean: torch.Tensor, std: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    r"""Gaussian CRPS ``std * (z * (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi))``.

    ``z = (y - mean) / std``; the result is averaged over all elements.
    """
    z = (y - mean) / std
    return (std * (z * (2 * _cdf(z) - 1) + 2 * _phi(z) - 1 / math.sqrt(math.pi))).mean()


def _expected_abs_normal(mean: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """``A(mu, s^2) = 2 s phi(mu/s) + mu (2 Phi(mu/s) - 1)``."""
    std = var.sqrt()
    z = mean / std
    return 2 * std * _phi(z) + mean * (2 * _cdf(z) - 1)


def crps_gaussian_mixture(means: torch.Tensor, vars: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    r"""CRPS of an equal-weight Gaussian mixture.

    ``CRPS = (1/M) sum_m A(y-mu_m, s_m^2)
    - (1/(2 M^2)) sum_m sum_m' A(mu_m-mu_m', s_m^2+s_m'^2)`` where
    ``A(mu, s^2) = E|N(mu, s^2)|``. Shapes match :func:`mixture_nll`; mean over rows and outputs.
    """
    first = _expected_abs_normal(y.unsqueeze(1) - means, vars).mean(dim=1)
    mean_diff = means.unsqueeze(2) - means.unsqueeze(1)
    var_sum = vars.unsqueeze(2) + vars.unsqueeze(1)
    second = _expected_abs_normal(mean_diff, var_sum).sum(dim=(1, 2)) / (2 * means.shape[1] ** 2)
    return (first - second).mean()


def categorical_nll(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean cross entropy ``-log softmax(logits)[target]`` for integer classes."""
    return F.cross_entropy(logits, target, reduction="mean")


def rps(probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    r"""Ranked probability score for ordered classes.

    Per row, ``(1/(C-1)) sum_{c=0}^{C-2} (F_c - 1[target <= c])^2`` where ``F`` is the
    cumulative distribution; mean over rows.
    """
    cumulative = probs.cumsum(dim=1)[:, :-1]
    c = torch.arange(probs.shape[1] - 1, device=probs.device)
    indicators = (target.unsqueeze(1) <= c.unsqueeze(0)).to(probs.dtype)
    return (cumulative - indicators).square().mean(dim=1).mean()


def brier(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean squared probability error ``mean((p - y)^2)``."""
    return (p - y).square().mean()
