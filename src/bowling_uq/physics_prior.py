r"""Closed-form two-zone skid -> roll model of the ball (requirements D3; M7 prior in phase 2).

A sphere (radius r, inertia I = k m r^2) slides on a plane with Coulomb friction mu. The slip of
the contact point is u = v + omega x (-r y). While u != 0:

.. math::

    \dot v = -\mu g \hat u, \qquad \dot u = -\mu g (1 + 1/k) \hat u,

so the slip keeps its direction and shrinks linearly, and the centre moves on a parabola. When u
reaches zero the ball rolls in a straight line (no rolling resistance, as in PhysX). The oil
pattern is a step: mu_oil for z < L, mu_dry beyond. Each phase is integrated exactly.

The release (plan §2.6): free flight from height h0 at velocity v (sin theta, 0, cos theta) with
spin omega_z about +z, so u_0 = (v_x + omega_z r, v_z). Landing: a friction impulse (per unit
mass) of mu c v_in along -u, with v_in = sqrt(2 g h0) (assessment F7). Theory for a bounce plus
the returning hop gives c = 1 + 2e = 1.24; against the Unity harness at dt = 0.01 the best fit is
c = 1.0 (entry_x RMS 3.8 mm vs 12 mm, angle RMS 0.03 deg, on the 12 clean sample rows), so the
default is 1.0. The gap is a dt-study item (speculative contact, F15).

This is the same contact model the Unity harness applies (``BallLaneFriction``), so on the oil
and dry zones it should agree with the simulator up to time discretisation and the landing hop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.81
RADIUS = 0.2159 / 2
INERTIA_RATIO = 0.4  # solid sphere


@dataclass(frozen=True)
class Lane:
    oil_length: float = 12.44
    mu_oil: float = 0.04
    mu_dry: float = 0.20
    head_pin_z: float = 18.2894
    half_width: float = 0.525
    side_limit: float = 0.525 + 0.6 * RADIUS


@dataclass(frozen=True)
class PriorResult:
    entry_x: float | None
    entry_angle: float | None
    skid_end_z: float | None
    landing_z: float
    exit_side_z: float | None
    oil_exit_slip: float | None


def _solve_z_hit(z0: float, vz: float, az: float, z_target: float, t_max: float) -> float | None:
    """Smallest t in (0, t_max] with z0 + vz t + az t^2 / 2 = z_target, or None."""
    a, b, c = 0.5 * az, vz, z0 - z_target
    if abs(a) < 1e-15:
        roots = [-c / b] if abs(b) > 1e-15 else []
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            return None
        s = math.sqrt(disc)
        roots = [(-b - s) / (2 * a), (-b + s) / (2 * a)]
    roots = [t for t in roots if 1e-12 < t <= t_max + 1e-12]
    return min(roots) if roots else None


def _solve_x_hit(x0: float, vx: float, ax: float, limit: float, t_max: float) -> float | None:
    hits = [t for target in (limit, -limit) if (t := _solve_z_hit(x0, vx, ax, target, t_max)) is not None]
    return min(hits) if hits else None


def predict(
    v: float,
    x0: float,
    h0: float,
    theta: float,
    omega_z: float,
    lane: Lane = Lane(),
    radius: float = RADIUS,
    k: float = INERTIA_RATIO,
    g: float = G,
    landing_impulse: float = 1.0,
) -> PriorResult:
    """Entry state at the head-pin plane, or a side exit (lane frame, SI)."""
    vx, vz = v * math.sin(theta), v * math.cos(theta)
    t_fly = math.sqrt(2 * h0 / g) if h0 > 0 else 0.0
    x, z = x0 + vx * t_fly, vz * t_fly
    landing_z = z
    ux, uz = vx + omega_z * radius, vz
    skid_end_z = oil_exit_slip = None

    if t_fly > 0:  # landing friction impulse (per unit mass), capped at the slip-stopping value
        slip = math.hypot(ux, uz)
        mu = lane.mu_oil if z < lane.oil_length else lane.mu_dry
        jt = min(mu * landing_impulse * g * t_fly, slip / (1 + 1 / k))
        if slip > 0:
            vx, vz = vx - jt * ux / slip, vz - jt * uz / slip
            ux, uz = ux * (1 - jt * (1 + 1 / k) / slip), uz * (1 - jt * (1 + 1 / k) / slip)

    for _ in range(6):  # phases: oil skid, dry skid, roll (plus zone crossings while rolling)
        slip = math.hypot(ux, uz)
        mu = lane.mu_oil if z < lane.oil_length else lane.mu_dry
        if slip > 1e-12:
            ex, ez = ux / slip, uz / slip
            ax, az = -mu * g * ex, -mu * g * ez
            t_end = slip / (mu * g * (1 + 1 / k))
        else:
            ax = az = 0.0
            t_end = math.inf
        horizon = t_end if math.isfinite(t_end) else 60.0
        events = {
            "oil": _solve_z_hit(z, vz, az, lane.oil_length, horizon) if z < lane.oil_length else None,
            "entry": _solve_z_hit(z, vz, az, lane.head_pin_z, horizon),
            "side": _solve_x_hit(x, vx, ax, lane.side_limit, horizon),
        }
        events = {name: t for name, t in events.items() if t is not None}
        name, t = min(events.items(), key=lambda kv: kv[1]) if events else ("roll", t_end)
        if math.isfinite(t_end) and t_end < t:
            name, t = "roll", t_end
        if not math.isfinite(t):
            return PriorResult(None, None, skid_end_z, landing_z, None, oil_exit_slip)

        x, z = x + vx * t + 0.5 * ax * t * t, z + vz * t + 0.5 * az * t * t
        vx, vz = vx + ax * t, vz + az * t
        shrink = mu * g * (1 + 1 / k) * t
        if slip > 1e-12:
            factor = max(0.0, 1 - shrink / slip)
            ux, uz = ux * factor, uz * factor

        if name == "entry":
            return PriorResult(x, math.atan2(vx, vz), skid_end_z, landing_z, None, oil_exit_slip)
        if name == "side":
            return PriorResult(None, None, skid_end_z, landing_z, z, oil_exit_slip)
        if name == "oil":
            oil_exit_slip = math.hypot(ux, uz)
            z = lane.oil_length + 1e-12
        if name == "roll":
            ux = uz = 0.0
            skid_end_z = z
    return PriorResult(None, None, skid_end_z, landing_z, None, oil_exit_slip)
