"""Write data/sample/inputs.jsonl for the WP1.9 harness check (stdlib only, seeded).

Stand-in until WP3.2's design.py exists: 12 design points from the MVP box (plan §4.1),
3 repeats each under the "both" noise model (plan §4.2). Deterministic for a given seed.

    python scripts/make_wp1_sample.py            # writes data/sample/inputs.jsonl
"""

import json
import math
import random
from pathlib import Path

SEED = 20261202
N_DESIGN, REPEATS = 12, 3
BOX = {
    "v": (6.0, 10.0),
    "x0": (-0.4, 0.4),
    "h0": (0.10, 0.20),
    "theta": (math.radians(-3.0), math.radians(3.0)),
    "omega_z": (0.0, 30.0),
}
SIGMA = {"v": 0.1, "x0": 0.01, "h0": 0.01, "theta": math.radians(0.2), "omega_z": 1.0}
SPOT_SIGMA, MASS_RANGE = 0.003, (1.53, 1.64)


def main() -> None:
    rng = random.Random(SEED)
    out = Path(__file__).resolve().parents[1] / "data" / "sample" / "inputs.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in range(N_DESIGN):
        nominal = {k: rng.uniform(lo, hi) for k, (lo, hi) in BOX.items()}
        for k in range(REPEATS):
            release = {name: value + rng.gauss(0.0, SIGMA[name]) for name, value in nominal.items()}
            release["h0"] = max(release["h0"], 0.0)
            release["omega_z"] = max(release["omega_z"], 0.0)
            rows.append(
                {
                    "run_id": len(rows),
                    "design_id": d,
                    "repeat_idx": k,
                    "release": release,
                    "nominal": nominal,
                    "deck": {
                        "dx": [rng.gauss(0.0, SPOT_SIGMA) for _ in range(10)],
                        "dz": [rng.gauss(0.0, SPOT_SIGMA) for _ in range(10)],
                        "mass": [rng.uniform(*MASS_RANGE) for _ in range(10)],
                    },
                    "lane": {"mu_oil_scale": 1.0},
                }
            )
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
