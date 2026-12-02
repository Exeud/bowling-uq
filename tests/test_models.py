"""Emulator fit/predict contracts and seeding behaviour on the committed sample (WP4)."""

from pathlib import Path

import numpy as np
import pytest

from bowling_uq import data
from bowling_uq.models import Categorical, GaussianMixture, make_model

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def sample_arrays(task):
    df = data.load_dataset(SAMPLE)
    split = data.split_iid(df["design_id"].unique(), seed=0)
    train = data.select(df, split.train)
    val = data.select(df, split.val)
    if task == "A":
        return (*data.task_a(train)[:2], *data.task_a(val)[:2])
    return (*data.task_b(train)[:2], *data.task_b(val)[:2])


def tiny_hparams(name):
    hp = {"max_epochs": 2, "patience": 2, "iters": 5, "k": 2, "hidden": 16, "batch_size": 32}
    probe = make_model(name, "A") if name != "m0" else make_model(name, "A")
    return {k: v for k, v in hp.items() if k in probe.DEFAULTS}


@pytest.mark.parametrize(("name", "task"), [(n, t) for n in ("m0", "m2", "m5", "m3") for t in ("A", "B")])
def test_models_fit_and_predict_on_sample(name, task):
    if task not in make_model(name, "A" if name == "m3" else task).tasks:
        with pytest.raises(ValueError):
            make_model(name, task)
        return
    X, y, X_val, y_val = sample_arrays(task)
    model = make_model(name, task, **tiny_hparams(name))
    info = model.fit(X, y, X_val, y_val, seed=0)
    pred = model.predict(X_val)
    assert info["n_params"] > 0 and info["train_s"] >= 0
    if task == "A":
        assert isinstance(pred, GaussianMixture)
        assert pred.mean.shape == pred.var.shape
        assert pred.mean.shape[0] == len(X_val) and pred.mean.shape[2] == 2
        assert (pred.var > 0).all()
    else:
        assert isinstance(pred, Categorical)
        assert pred.probs.shape == (len(X_val), 11)
        np.testing.assert_allclose(pred.probs.sum(axis=1), 1.0, rtol=1e-6)


@pytest.mark.parametrize("name", ["m2", "m5"])
def test_net_models_are_seed_reproducible_but_seed_dependent(name):
    X, y, X_val, y_val = sample_arrays("A")
    hp = tiny_hparams(name)

    def fit(seed):
        model = make_model(name, "A", **hp)
        model.fit(X, y, X_val, y_val, seed=seed)
        return model.predict(X_val).mean

    one, again, other = fit(0), fit(0), fit(1)
    np.testing.assert_array_equal(one, again)
    assert not np.allclose(one, other)


def test_m0_task_b_has_no_zero_probabilities():
    X, y, X_val, _ = sample_arrays("B")
    model = make_model("m0", "B")
    model.fit(X, y, X_val[:0], y[:0], seed=0)
    assert (model.predict(X_val).probs > 0).all()


def test_unknown_hparams_and_m3_task_b_are_rejected():
    with pytest.raises(ValueError):
        make_model("m2", "A", hiddenness=3)
    with pytest.raises(ValueError):
        make_model("m3", "B")


def test_m5_recovers_heteroscedastic_noise_scale():
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, 2000)
    std = 0.1 + 0.4 * (x > 0)
    y1 = np.sin(x) + rng.normal(0, std)
    X = np.column_stack([x, np.zeros((len(x), 4))])
    Y = np.column_stack([y1, np.cos(x) + rng.normal(0, std)])
    order = rng.permutation(len(x))
    train, val = order[:1600], order[1600:]
    model = make_model("m5", "A", k=3, hidden=32, max_epochs=150, patience=40, batch_size=256, lr=3e-3)
    model.fit(X[train], Y[train], X[val], Y[val], seed=0)
    pred = model.predict(X[val])
    pred_std = np.sqrt(pred.var[:, :, 0].mean(axis=1))
    for positive in (False, True):
        mask = (x[val] > 0) == positive
        truth = 0.5 if positive else 0.1
        assert pred_std[mask].mean() == pytest.approx(truth, rel=0.3)
