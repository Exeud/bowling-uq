"""The closed-form skid -> roll prior: limits, symmetry, and agreement with the Unity harness."""

import math
from pathlib import Path

import numpy as np
import pytest

from bowling_uq import data, design, toy
from bowling_uq.physics_prior import Lane, predict

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_a_straight_ball_stays_straight_and_ends_up_rolling():
    p = predict(8.0, 0.1, 0.15, 0.0, 0.0)
    assert p.entry_x == pytest.approx(0.1, abs=1e-9)
    assert p.entry_angle == pytest.approx(0.0, abs=1e-12)
    # Pure skid -> roll: forward slip 8 m/s decays at mu g (1 + 1/k) = 0.04 * 9.81 * 3.5 on oil,
    # i.e. it is not finished on the oil (12.44 m) but is on the dry part.
    assert p.oil_exit_slip > 0 and lane_z(p.skid_end_z) == "dry"


def lane_z(z):
    return "oil" if z < Lane().oil_length else "dry"


def test_spin_mirrors_with_the_lane():
    a = predict(8.0, 0.2, 0.15, 0.01, 10.0)
    b = predict(8.0, -0.2, 0.15, -0.01, -10.0)
    assert a.entry_x == pytest.approx(-b.entry_x, abs=1e-9)
    assert a.entry_angle == pytest.approx(-b.entry_angle, abs=1e-12)


def test_more_spin_hooks_further_left():
    xs = [predict(8.0, 0.15, 0.15, 0.0, w).entry_x for w in (0.0, 5.0, 10.0, 20.0)]
    assert all(b < a for a, b in zip(xs, xs[1:], strict=False))


def test_side_exit_happens_where_the_harness_removes_the_ball():
    p = predict(8.0, 0.4, 0.15, math.radians(3.0), 0.0)
    assert p.entry_x is None
    # Unity's sanity scenario exits at z = 3.484 m. The harness ball tips over the edge once its centre
    # passes |x| = 0.525 m and gains lateral speed, so it leaves ~0.14 m sooner than this flat-plane model.
    assert 3.48 <= p.exit_side_z <= 3.48 + 0.2


def test_prior_agrees_with_the_unity_harness_on_the_sample():
    df = data.load_dataset(SAMPLE)
    rows = df[df["entry_x"].notna() & ~df["entry_extrapolated"]]
    assert len(rows) >= 5
    dx, da = [], []
    for _, r in rows.iterrows():
        p = predict(r.v, r.x0, r.h0, r.theta, r.omega_z)
        dx.append(r.entry_x - p.entry_x)
        da.append(r.entry_angle - p.entry_angle)
    assert np.sqrt(np.mean(np.square(dx))) < 0.01, "entry_x within 1 cm RMS"
    # Tolerance 0.5 deg, not the 0.2 deg the no-hop rows achieve: the landing contact is
    # quantized to dt steps (and applied above the lane, F15), so the friction impulse at
    # landing is non-smooth in h0 - near-identical repeats differ by ~0.7 deg at dt 0.01
    # (assessment F18). The prior is smooth and cannot follow that; it converges with dt.
    assert np.degrees(np.sqrt(np.mean(np.square(da)))) < 0.5, "entry angle within 0.5 deg RMS"


def test_toy_simulator_writes_a_loadable_dataset(tmp_path):
    c = design.DesignConfig("toy", 1, 16, 4, "both", {k: v for k, v in design_box().items()})
    out = design.write_dataset(c, tmp_path)
    toy.run(out)
    df = data.load_dataset(out)
    assert len(df) == 64 and df["pins_down"].between(0, 10).all()
    assert (df.loc[df["gutter"], "pins_down"] == 0).all()
    again = tmp_path / "again"
    design.write_dataset(c, again)
    toy.run(again / "toy")
    assert (out / "outputs.jsonl").read_bytes() == (again / "toy" / "outputs.jsonl").read_bytes()


def design_box():
    return {
        "v": [6.0, 10.0],
        "x0": [-0.3, 0.3],
        "h0": [0.1, 0.2],
        "theta": [-0.03, 0.03],
        "omega_z": [0.0, 20.0],
    }
