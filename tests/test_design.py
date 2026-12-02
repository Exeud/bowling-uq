"""Design reproducibility and the Unity contract for generated datasets (WP3.4)."""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from bowling_uq import design
from bowling_uq.physics_prior import Lane as PriorLane
from bowling_uq.physics_prior import predict
from bowling_uq.schema import RELEASE_KEYS, RunInput, SchemaError, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
BOX = {
    "v": [6.0, 10.0],
    "x0": [-0.4, 0.4],
    "h0": [0.1, 0.2],
    "theta": [-0.05236, 0.05236],
    "omega_z": [0.0, 30.0],
}


def cfg(**kw) -> design.DesignConfig:
    base = {"dataset_id": "t", "seed": 3, "n_design": 16, "repeats": 4, "noise": "both", "box": BOX}
    base.update(kw)
    c = design.DesignConfig(**base)
    c.validate()
    return c


def test_same_config_gives_byte_identical_files(tmp_path):
    a = design.write_dataset(cfg(), tmp_path / "a")
    b = design.write_dataset(cfg(), tmp_path / "b")
    for name in ("inputs.jsonl", "sim_settings.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_different_seed_changes_the_design():
    a, _ = design.generate(cfg(seed=1))
    b, _ = design.generate(cfg(seed=2))
    assert a[0].nominal != b[0].nominal


def test_noise_does_not_depend_on_dataset_size():
    small, _ = design.generate(cfg(n_design=8, repeats=2))
    large, _ = design.generate(cfg(n_design=16, repeats=4))
    by_key = {(r.design_id, r.repeat_idx): r for r in large}
    for r in small:
        other = by_key[(r.design_id, r.repeat_idx)]
        assert r.nominal == other.nominal and r.release == other.release and r.deck == other.deck


def test_nominal_points_cover_the_box():
    rows, _ = design.generate(cfg(n_design=64, repeats=1, noise="none"))
    pts = np.array([r.nominal.as_array() for r in rows])
    for j, k in enumerate(RELEASE_KEYS):
        lo, hi = BOX[k]
        assert pts[:, j].min() >= lo and pts[:, j].max() <= hi
        assert pts[:, j].max() - pts[:, j].min() > 0.8 * (hi - lo), f"{k} poorly covered"


def test_noise_none_reproduces_the_nominal_release():
    rows, _ = design.generate(cfg(noise="none"))
    assert all(r.release == r.nominal and r.deck is None and r.lane is None for r in rows)


@pytest.mark.parametrize(
    ("noise", "release", "deck", "lane"),
    [
        ("release", True, False, False),
        ("deck", False, True, False),
        ("both", True, True, False),
        ("lane", False, False, True),
    ],
)
def test_noise_models_switch_the_right_components(noise, release, deck, lane):
    rows, _ = design.generate(cfg(noise=noise))
    assert any(r.release != r.nominal for r in rows) == release
    assert all((r.deck is not None) == deck for r in rows)
    assert all((r.lane is not None) == lane for r in rows)


def test_noise_magnitudes_match_the_plan():
    rows, _ = design.generate(cfg(n_design=64, repeats=16, noise="both"))
    sigma = design.DEFAULT_NOISE_PARAMS["release_sigma"]
    for k in ("v", "x0", "theta"):
        d = np.array([getattr(r.release, k) - getattr(r.nominal, k) for r in rows])
        assert d.std() == pytest.approx(sigma[k], rel=0.1), k
    masses = np.array([m for r in rows for m in r.deck.mass])
    assert masses.min() >= 1.53 and masses.max() <= 1.64
    spots = np.array([x for r in rows for x in r.deck.dx])
    assert spots.std() == pytest.approx(0.003, rel=0.1)


def test_release_noise_is_clipped_to_physical_limits():
    box = dict(BOX, omega_z=[0.0, 0.0], h0=[0.0, 0.0])
    rows, clipped = design.generate(cfg(box=box))
    assert all(r.release.omega_z >= 0 and r.release.h0 >= 0 for r in rows)
    assert clipped["omega_z"] > 0 and clipped["h0"] > 0


def test_run_ids_are_unique_and_ordered():
    rows, _ = design.generate(cfg())
    assert [r.run_id for r in rows] == list(range(len(rows)))


def test_written_inputs_parse_strictly_and_round_trip(tmp_path):
    out = design.write_dataset(cfg(), tmp_path)
    rows = read_jsonl(out / "inputs.jsonl", RunInput)
    again, _ = design.generate(cfg())
    assert rows == again
    meta = json.loads((out / "design.json").read_text())
    assert meta["n_runs"] == len(rows)


def test_datasets_are_immutable(tmp_path):
    design.write_dataset(cfg(), tmp_path)
    with pytest.raises(FileExistsError):
        design.write_dataset(cfg(), tmp_path)
    design.write_dataset(cfg(), tmp_path, force=True)


def test_aim_theta_solves_the_prior_entry_position():
    limit = 0.05236
    theta, clipped = design.aim_theta(8.0, 0.2, 0.15, 10.0, 0.064, limit)
    assert not clipped and abs(theta) <= limit
    hit = predict(8.0, 0.2, 0.15, theta, 10.0, lane=PriorLane(side_limit=math.inf))
    assert hit.entry_x == pytest.approx(0.064, abs=1e-6)


def test_aim_theta_clips_unreachable_targets_to_the_right_sign():
    limit = 0.05236
    assert design.aim_theta(8.0, 0.2, 0.15, 10.0, 10.0, limit) == (limit, True)
    assert design.aim_theta(8.0, 0.2, 0.15, 10.0, -10.0, limit) == (-limit, True)


def test_aimed_config_is_reproducible_and_matches_the_sobol_targets():
    c = cfg(noise="none", n_design=16, repeats=1, aim={"entry_x": [-0.2, 0.2]})
    rows, _ = design.generate(c)
    again, _ = design.generate(c)
    assert rows == again
    limit = BOX["theta"][1]
    assert all(abs(r.nominal.theta) <= limit for r in rows)

    design_box = dict(BOX, theta=c.aim["entry_x"])
    targets = design.sobol_points(c.n_design, design_box, c.seed)[:, RELEASE_KEYS.index("theta")]
    lane = PriorLane(side_limit=math.inf)
    for row in rows:
        target = float(targets[row.design_id])
        theta, clipped = design.aim_theta(
            row.nominal.v, row.nominal.x0, row.nominal.h0, row.nominal.omega_z, target, limit
        )
        if not clipped:
            hit = predict(
                row.nominal.v,
                row.nominal.x0,
                row.nominal.h0,
                row.nominal.theta,
                row.nominal.omega_z,
                lane=lane,
            )
            assert row.nominal.theta == pytest.approx(theta, abs=1e-12)
            assert hit.entry_x == pytest.approx(target, abs=1e-6)


def test_aimed_config_validation():
    with pytest.raises(SchemaError):
        cfg(aim={"entry_x": [-0.2, 0.2], "pocket": 0.064})
    asymmetric = dict(BOX, theta=[-0.02, 0.05236])
    with pytest.raises(SchemaError):
        cfg(box=asymmetric, aim={"entry_x": [-0.2, 0.2]})


def test_sim_overrides_must_name_existing_settings():
    s = design.sim_settings(cfg(sim={"dt": 0.005, "oil": {"mu_oil": 0.05}}))
    assert s["dt"] == 0.005 and s["oil"]["mu_oil"] == 0.05 and s["oil"]["mu_dry"] == 0.2
    assert s["noise_model"] == "both"
    with pytest.raises(SchemaError):
        design.sim_settings(cfg(sim={"d_t": 0.005}))
    with pytest.raises(SchemaError):
        design.sim_settings(cfg(sim={"oil": {"mu_wet": 0.05}}))


def test_default_settings_have_the_unity_key_structure():
    """configs/sim_settings_default.json must match what the C# harness writes (data/sample)."""

    def keys(d, prefix=""):
        out = set()
        for k, v in d.items():
            out.add(prefix + k)
            if isinstance(v, dict):
                out |= keys(v, prefix + k + ".")
        return out

    default = json.loads((ROOT / "configs" / "sim_settings_default.json").read_text())
    unity = json.loads((ROOT / "data" / "sample" / "sim_settings.json").read_text())
    assert keys(default) == keys(unity)
    assert default["schema"] == "bowling-uq.sim_settings.v1"


def test_configs_in_the_repo_are_valid():
    for path in sorted((ROOT / "configs").glob("design_*.yaml")):
        c = design.DesignConfig.load(path)
        design.sim_settings(c)
        pow2 = math.log2(c.n_design).is_integer() or c.n_design < 64
        assert pow2 or c.dataset_id.startswith("pilot"), f"{path.name}: prefer a power of 2"


def test_bad_configs_are_rejected():
    with pytest.raises(SchemaError):
        cfg(noise="loud")
    with pytest.raises(SchemaError):
        cfg(box={k: v for k, v in BOX.items() if k != "h0"})
    with pytest.raises(SchemaError):
        cfg(noise_params={"release_sigma": {"spin": 1.0}})
    assert dataclasses.is_dataclass(cfg())
