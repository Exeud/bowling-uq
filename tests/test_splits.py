"""Split integrity, aggregation and normalisation (WP3.4)."""

import numpy as np
import pandas as pd
import pytest

from bowling_uq import data


def fake_runs(n_design=40, repeats=5, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_design):
        nom = {
            "nom_v": rng.uniform(6, 10),
            "nom_x0": rng.uniform(-0.4, 0.4),
            "nom_h0": 0.15,
            "nom_theta": 0.0,
            "nom_omega_z": rng.uniform(0, 30),
        }
        for k in range(repeats):
            pins = int(rng.integers(0, 11))
            hit = pins > 0
            rows.append(
                {
                    "run_id": d * repeats + k,
                    "design_id": d,
                    "repeat_idx": k,
                    **nom,
                    **{c[4:]: v for c, v in nom.items()},
                    "entry_x": rng.normal() if hit else np.nan,
                    "entry_angle": rng.normal() if hit else np.nan,
                    "pins_down": pins,
                    "strike": pins == 10,
                    "gutter": not hit,
                }
            )
    return pd.DataFrame(rows)


def test_iid_split_is_disjoint_complete_and_70_15_15():
    ids = np.arange(100)
    s = data.split_iid(ids, seed=1)
    s.check(ids)
    assert (len(s.train), len(s.val), len(s.test)) == (70, 15, 15)


def test_splits_are_reproducible_and_seed_dependent():
    ids = np.arange(100)
    assert data.split_iid(ids, 1).to_dict() == data.split_iid(ids, 1).to_dict()
    assert data.split_iid(ids, 1).to_dict() != data.split_iid(ids, 2).to_dict()


def test_repeats_never_straddle_splits():
    df = fake_runs()
    s = data.split_iid(df["design_id"].to_numpy(), seed=0)
    parts = [data.select(df, p) for p in (s.train, s.val, s.test)]
    assert sum(len(p) for p in parts) == len(df)
    for a in range(3):
        for b in range(a + 1, 3):
            assert not set(parts[a]["design_id"]) & set(parts[b]["design_id"])
    assert all(len(p.groupby("design_id").size().unique()) == 1 for p in parts)


def test_ood_split_holds_out_everything_above_the_threshold():
    agg = data.aggregate(fake_runs())
    s = data.split_ood(agg, "nom_v", 9.0, seed=0)
    s.check(agg["design_id"].to_numpy())
    v = agg.set_index("design_id")["nom_v"]
    assert (v[s.test] >= 9.0).all()
    assert (v[np.concatenate([s.train, s.val])] < 9.0).all()
    assert s.name == "ood_nom_v_ge_9"


def test_data_efficiency_subsets_are_nested():
    s = data.split_iid(np.arange(300), seed=0)
    small, mid = data.subsample_train(s, 50, seed=4), data.subsample_train(s, 200, seed=4)
    assert len(small.train) == 50 and len(mid.train) == 200
    assert set(small.train) <= set(mid.train) <= set(s.train)
    assert np.array_equal(small.test, s.test) and np.array_equal(small.val, s.val)
    assert data.subsample_train(s, None, 4) is s


def test_split_check_catches_overlap():
    bad = data.Split("bad", np.array([1, 2]), np.array([2]), np.array([3]))
    with pytest.raises(ValueError):
        bad.check()


def test_aggregate_gives_one_row_per_design_with_a_distribution():
    df = fake_runs(n_design=10, repeats=8)
    agg = data.aggregate(df)
    assert len(agg) == 10 and (agg["n"] == 8).all()
    probs = agg[[f"p{c}" for c in range(11)]].to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    first = df[df["design_id"] == 0]
    assert agg.loc[0, "pins_down_mean"] == pytest.approx(first["pins_down"].mean())
    assert agg.loc[0, "n_entry"] == first["entry_x"].notna().sum()


def test_task_arrays_use_nominal_inputs_and_drop_missing_entries():
    df = fake_runs()
    X, y, g = data.task_a(df)
    assert X.shape[1] == 5 and y.shape[1] == 2 and not np.isnan(y).any()
    assert len(X) == df["entry_x"].notna().sum() and len(g) == len(X)
    Xb, pins, _ = data.task_b(df)
    assert len(Xb) == len(df) and pins.dtype == np.int64
    np.testing.assert_array_equal(Xb[:, 0], df["nom_v"].to_numpy())
    with pytest.raises(ValueError):
        data.input_columns("raw")


def test_normaliser_round_trips_and_serialises():
    X = np.random.default_rng(0).normal([8, 0, 0.15, 0, 15], [1, 0.2, 0.03, 0.03, 8], size=(200, 5))
    n = data.Normaliser.fit(X)
    Z = n.transform(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(n.inverse(Z), X)
    m = data.Normaliser.from_dict(n.to_dict())
    np.testing.assert_allclose(m.transform(X), Z)
    const = data.Normaliser.fit(np.ones((5, 2)))
    assert np.isfinite(const.transform(np.ones((5, 2)))).all()
