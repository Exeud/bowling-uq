"""Scoring-rule equations, numerical integration and autograd checks (WP4)."""

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import norm

from bowling_uq import losses


def test_gaussian_nll_matches_torch_normal():
    torch.manual_seed(0)
    mean = torch.randn(4, 3)
    var = torch.rand(4, 3) + 0.2
    y = torch.randn(4, 3)
    expected = -torch.distributions.Normal(mean, var.sqrt()).log_prob(y).mean()
    assert losses.gaussian_nll(mean, var, y) == pytest.approx(float(expected), rel=1e-12)


def _crps_quad(cdf, y):
    value, err = quad(lambda x: (cdf(x) - float(x >= y)) ** 2, -np.inf, np.inf, epsabs=1e-10)
    assert err < 1e-7
    return value


def test_crps_gaussian_matches_numerical_integration():
    cases = [(0.2, 0.7, -0.4), (-1.0, 1.3, 0.8), (2.0, 0.4, 2.5)]
    vals = []
    expected = []
    for mean, std, y in cases:
        got = losses.crps_gaussian(torch.tensor(mean), torch.tensor(std), torch.tensor(y))
        vals.append(float(got))
        expected.append(_crps_quad(lambda x, m=mean, s=std: norm.cdf((x - m) / s), y))
    np.testing.assert_allclose(vals, expected, rtol=1e-6)


def test_crps_gaussian_mixture_matches_numerical_integration():
    means = np.array([-0.7, 0.4, 1.2])
    vars_ = np.array([0.2, 0.5, 0.1])
    y = 0.15

    def cdf(x):
        return np.mean([norm.cdf((x - m) / np.sqrt(v)) for m, v in zip(means, vars_, strict=True)])

    expected = _crps_quad(cdf, y)
    got = losses.crps_gaussian_mixture(
        torch.tensor(means)[None, :, None], torch.tensor(vars_)[None, :, None], torch.tensor([[y]])
    )
    assert float(got) == pytest.approx(expected, rel=1e-6)


def test_mixtures_with_one_component_equal_single_gaussian_forms():
    torch.manual_seed(1)
    mean = torch.randn(5, 2)
    var = torch.rand(5, 2) + 0.1
    y = torch.randn(5, 2)
    means, vars_ = mean[:, None, :], var[:, None, :]
    assert losses.mixture_nll(means, vars_, y) == pytest.approx(float(losses.gaussian_nll(mean, var, y)))
    mix = losses.crps_gaussian_mixture(means, vars_, y)
    single = losses.crps_gaussian(mean, var.sqrt(), y)
    assert mix == pytest.approx(float(single), rel=1e-10)


def test_losses_gradcheck():
    torch.manual_seed(2)
    mean = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
    var = torch.rand(2, 2, dtype=torch.float64) + 0.4
    var.requires_grad_()
    y = torch.randn(2, 2, dtype=torch.float64)
    assert torch.autograd.gradcheck(losses.gaussian_nll, (mean, var, y))
    assert torch.autograd.gradcheck(losses.crps_gaussian, (mean, var.sqrt(), y))

    means = torch.randn(2, 3, 2, dtype=torch.float64, requires_grad=True)
    vars_m = torch.rand(2, 3, 2, dtype=torch.float64) + 0.4
    vars_m.requires_grad_()
    assert torch.autograd.gradcheck(losses.mixture_nll, (means, vars_m, y))
    assert torch.autograd.gradcheck(losses.crps_gaussian_mixture, (means, vars_m, y))


def test_rps_one_hot_correct_and_hand_computed_case():
    correct = torch.tensor([[0.0, 0.0, 1.0]])
    assert losses.rps(correct, torch.tensor([2])) == pytest.approx(0.0)
    probs = torch.tensor([[0.2, 0.3, 0.5]])
    assert losses.rps(probs, torch.tensor([1])) == pytest.approx(0.145)


def test_categorical_nll_matches_log_softmax():
    torch.manual_seed(3)
    logits = torch.randn(6, 11)
    target = torch.randint(0, 11, (6,))
    expected = -torch.log_softmax(logits, dim=1)[torch.arange(6), target].mean()
    assert losses.categorical_nll(logits, target) == pytest.approx(float(expected), rel=1e-12)
