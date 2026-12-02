"""Toy simulator (WP3.6): the closed-form trajectory prior plus a heuristic pinfall.

Reads a dataset's ``inputs.jsonl`` and writes an ``outputs.jsonl`` with the same schema as the
Unity harness, so models and evaluation (WP4, WP5) can be developed before real data exists.
It is **not** a stand-in for the simulator in any result: its pinfall is a made-up function.

Pinfall heuristic, from the entry offset to the right-handed pocket d = entry_x - 0.064 m and the
entry angle a (negative = into the pocket):
    * strike probability exp(-(d / 0.03)^2) * sigmoid((-a_deg - 2) / 1);
    * otherwise pins_down ~ Binomial(9, exp(-(d / 0.15)^2)), so a miss is far from the pocket;
    * a gutter (side exit before the plane) scores 0.
All randomness comes from ``rng_for(seed, 3, run_id)``.

Usage::

    python -m bowling_uq.toy data/<id>            # writes data/<id>/outputs.jsonl
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from bowling_uq.physics_prior import RADIUS, predict
from bowling_uq.schema import RunInput, RunOutput, read_jsonl, write_jsonl
from bowling_uq.seeding import rng_for

POCKET_X = 0.064


def toy_output(row: RunInput, seed: int = 0) -> RunOutput:
    r = row.release
    p = predict(r.v, r.x0, r.h0, r.theta, r.omega_z)
    rng = rng_for(seed, 3, row.run_id)
    if p.entry_x is None:
        pins = 0
    else:
        d = p.entry_x - POCKET_X
        a = math.degrees(p.entry_angle)
        p_strike = math.exp(-((d / 0.03) ** 2)) / (1 + math.exp(-(-a - 2.0)))
        pins = 10 if rng.random() < p_strike else int(rng.binomial(9, math.exp(-((d / 0.15) ** 2))))
    mask_bits = rng.permutation(10)[:pins]
    mask = sum(1 << int(b) for b in mask_bits)
    gutter = p.entry_x is None
    return RunOutput(
        run_id=row.run_id,
        error=None,
        landing_z=p.landing_z,
        landing_vy_in=-math.sqrt(2 * 9.81 * r.h0),
        landing_vy_out=0.12 * math.sqrt(2 * 9.81 * r.h0),
        hop_max=None,
        rebounds=1 if r.h0 > 0 else 0,
        entry_x=p.entry_x,
        entry_angle=p.entry_angle,
        entry_extrapolated=False,
        first_pin_contact_z=None if gutter else 18.2894 - RADIUS - 0.072,
        skid_end_z=p.skid_end_z,
        breakpoint_z=None,
        breakpoint_x=None,
        oil_exit_slip=p.oil_exit_slip,
        pins_down=pins,
        pin_mask=mask,
        strike=pins == 10,
        gutter=gutter,
        exit_reason="side" if gutter else "end",
        exit_z=p.exit_side_z if gutter else 19.39,
        exit_x=None,
        pins_down_tilt=pins,
        counter_disagree=False,
        t_settle=4.0,
        timeout=False,
        awake_mask=0,
        steps=400,
        state_hash=None,
        wall_ms=0.0,
    )


def run(dataset: str | Path, seed: int = 0) -> Path:
    dataset = Path(dataset)
    rows = read_jsonl(dataset / "inputs.jsonl", RunInput)
    out = dataset / "outputs.jsonl"
    write_jsonl(out, (toy_output(r, seed) for r in rows))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", help="dataset directory with inputs.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(f"wrote {run(args.dataset, args.seed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
