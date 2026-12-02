"""Exact-GP recovery on a noisy one-dimensional function (WP4)."""

import numpy as np

from bowling_uq.models import make_model


def test_gp_recovers_noisy_sine_and_improves_nlml():
    rng = np.random.default_rng(0)
    x = np.linspace(-3, 3, 60)
    noise = 0.1
    y = np.sin(x) + rng.normal(0, noise, len(x))
    X = x[:, None]
    Y = y[:, None]
    grid = np.linspace(-3, 3, 200)[:, None]
    model = make_model("m3", "A", iters=200, lr=0.05)
    info = model.fit(X, Y, grid[:20], np.sin(grid[:20]), seed=0)
    pred = model.predict(grid)
    rmse = np.sqrt(np.mean((pred.mean[:, 0, 0] - np.sin(grid[:, 0])) ** 2))
    assert rmse < 0.1
    assert 0.05 <= model.noise_std_physical_[0] <= 0.2
    latent_train = np.sqrt(model.predict_latent(X).var[:, 0, 0]).mean()
    latent_far = np.sqrt(model.predict_latent(np.array([[6.0]])).var[0, 0, 0])
    assert latent_train < latent_far
    assert info["final_nlml"] < info["init_nlml"]
