"""Metric correctness on synthetic predictors with known calibration (WP5.1)."""

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import norm

from bowling_uq import losses, metrics


def _calibrated(n=40000, d=2, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=(n, 1, d))
    var = rng.uniform(0.1, 2.0, size=(n, 1, d))
    y = mu[:, 0] + np.sqrt(var[:, 0]) * rng.normal(size=(n, d))
    return mu, var, y


def test_calibrated_gaussian_has_zero_ece_and_nominal_coverage():
    mu, var, y = _calibrated()
    m = metrics.regression_metrics(mu, var, y)
    assert np.all(m["pit_ece"] < 0.01)
    for level in metrics.COVERAGE_LEVELS:
        assert m[f"cov{round(level * 100)}"] == pytest.approx(np.full(2, level), abs=0.01)


def test_overconfident_predictor_undercovers():
    mu, var, y = _calibrated()
    m = metrics.regression_metrics(mu, var / 4, y)
    # half the std: the 90% interval is +-0.82 true sigma, coverage 2 Phi(0.822) - 1 = 0.589
    assert m["cov90"] == pytest.approx(np.full(2, 2 * norm.cdf(norm.ppf(0.95) / 2) - 1), abs=0.01)
    assert np.all(m["pit_ece"] > 0.05)


def test_calibrated_mixture_pit_is_uniform():
    rng = np.random.default_rng(1)
    n, k = 30000, 3
    mean = rng.normal(size=(n, k, 1)) * 2
    var = rng.uniform(0.2, 1.0, size=(n, k, 1))
    comp = rng.integers(k, size=n)
    y = mean[np.arange(n), comp] + np.sqrt(var[np.arange(n), comp]) * rng.normal(size=(n, 1))
    pit = metrics.mixture_cdf(mean, var, y)
    assert metrics.pit_ece(pit)[0] < 0.01
    assert metrics.central_coverage(pit, 0.9)[0] == pytest.approx(0.9, abs=0.01)


def test_mixture_scores_match_losses_module():
    rng = np.random.default_rng(2)
    mean = rng.normal(size=(50, 4, 2))
    var = rng.uniform(0.1, 1.0, size=(50, 4, 2))
    y = rng.normal(size=(50, 2))
    t = [torch.tensor(a, dtype=torch.float64) for a in (mean, var, y)]
    assert metrics.mixture_nll(mean, var, y).mean() == pytest.approx(float(losses.mixture_nll(*t)), rel=1e-10)
    crps = float(losses.crps_gaussian_mixture(*t))
    assert metrics.mixture_crps(mean, var, y).mean() == pytest.approx(crps, rel=1e-10)


def test_mixture_crps_matches_quadrature():
    mean = np.array([[[-0.5], [1.0]]])
    var = np.array([[[0.3], [0.8]]])
    y = np.array([[0.2]])

    def cdf(x):
        return float(metrics.mixture_cdf(mean, var, np.array([[x]]))[0, 0])

    expected, _ = quad(lambda x: (cdf(x) - float(x >= 0.2)) ** 2, -20, 20, points=[0.2], limit=200)
    assert metrics.mixture_crps(mean, var, y)[0, 0] == pytest.approx(expected, rel=1e-6)


def test_mixture_moments():
    mean = np.array([[[0.0], [2.0]]])
    var = np.array([[[1.0], [1.0]]])
    mu, v = metrics.mixture_moments(mean, var)
    assert mu[0, 0] == pytest.approx(1.0)
    assert v[0, 0] == pytest.approx(2.0)


def test_binned_coverage_splits_ties_and_detects_heteroscedastic_miscalibration():
    rng = np.random.default_rng(3)
    n = 30000
    sigma = rng.choice([0.5, 1.0, 2.0], size=(n, 1))
    y = sigma * rng.normal(size=(n, 1))
    # homoscedastic predictor with the right average variance
    var = np.full((n, 1, 1), (sigma**2).mean())
    pit = metrics.mixture_cdf(np.zeros((n, 1, 1)), var, y)
    by_noise = metrics.binned_coverage(pit, sigma)
    assert by_noise[0, 0] > 0.97 and by_noise[2, 0] < 0.8
    # binning by its own constant predicted std still gives 3 non-empty, near-marginal bins
    flat = metrics.binned_coverage(pit, np.sqrt(var[:, 0]))
    assert np.all(np.isfinite(flat))


def test_design_std():
    y = np.array([[1.0], [3.0], [5.0], [7.0]])
    g = np.array([0, 0, 1, 2])
    s = metrics.design_std(y, g)
    assert s[0, 0] == pytest.approx(np.sqrt(2.0)) and s[1, 0] == s[0, 0]
    assert np.isnan(s[2, 0])


def test_categorical_scores_match_losses_module():
    rng = np.random.default_rng(4)
    probs = rng.dirichlet(np.ones(11), size=200)
    y = rng.integers(11, size=200)
    tp, ty = torch.tensor(probs), torch.tensor(y)
    assert metrics.rps(probs, y).mean() == pytest.approx(float(losses.rps(tp, ty)), rel=1e-12)
    nll = float(losses.categorical_nll(tp.log(), ty))
    assert metrics.log_score(probs, y).mean() == pytest.approx(nll, rel=1e-12)


def test_binary_ece_zero_for_calibrated_and_positive_for_overconfident():
    rng = np.random.default_rng(5)
    p = rng.uniform(size=100000)
    y = rng.uniform(size=p.size) < p
    assert metrics.binary_ece(p, y) < 0.01
    assert metrics.binary_ece(np.clip(2 * p - 0.5, 0, 1), y) > 0.1
    count, mean_p, freq = metrics.reliability_bins(np.array([0.05, 0.05, 0.95]), np.array([0, 1, 1]))
    assert count[0] == 2 and freq[0] == 0.5 and mean_p[9] == pytest.approx(0.95) and np.isnan(freq[5])


def test_kl_empirical_zero_when_prediction_equals_repeats():
    y = np.array([0, 0, 1, 3, 3, 3])
    g = np.array([0, 0, 0, 1, 1, 1])
    q = np.zeros((6, 4))
    q[:3] = [2 / 3, 1 / 3, 0, 0]
    q[3:] = [0, 0, 0, 1]
    assert metrics.kl_empirical(q, y, g) == pytest.approx([0.0, 0.0])
    q2 = np.full((6, 4), 0.25)
    assert np.all(metrics.kl_empirical(q2, y, g) > 0)


def test_predictive_median_and_entropy():
    probs = np.array([[0.2, 0.2, 0.6], [0.5, 0.0, 0.5], [0.0, 0.0, 1.0]])
    assert metrics.predictive_median(probs).tolist() == [2, 0, 2]
    assert metrics.entropy(probs)[2] == 0.0
    assert metrics.entropy(np.full((1, 4), 0.25))[0] == pytest.approx(np.log(4))


def test_loo_noise_binning_is_unbiased_where_in_sample_binning_is_not():
    rng = np.random.default_rng(6)
    n_design, k = 3000, 10
    sigma = rng.uniform(0.5, 2.0, size=n_design)
    g = np.repeat(np.arange(n_design), k)
    s = sigma[g][:, None]
    y = s * rng.normal(size=(len(g), 1))
    pit = metrics.mixture_cdf(np.zeros((len(g), 1, 1)), (s**2)[:, None, :], y)  # calibrated
    naive = metrics.binned_coverage(pit, metrics.design_std(y, g))[:, 0]
    loo = metrics.binned_coverage(pit, metrics.loo_design_std(y, g))[:, 0]
    assert naive[0] > 0.93 and naive[2] < 0.87
    assert loo == pytest.approx(np.full(3, 0.9), abs=0.01)
