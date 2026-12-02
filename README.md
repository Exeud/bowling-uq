# bowling-uq

Emulators with calibrated uncertainty for a PhysX tenpin bowling simulator.

The simulator is the bowling lane of the ExeudVR WebXR project (Unity 6, PhysX), driven by a
deterministic harness. This repository is the Python side: it designs simulator runs, loads the
results, and (from WP4) trains and evaluates emulators that return a **calibrated distribution over
outcomes** for a release (ball speed, position, height, angle and spin):

- **T-A trajectory:** release → (entry_x, entry_angle) at the head pin;
- **T-B pinfall:** release → distribution over pins down (0–10) and P(strike).

> **Status:** work in progress. The harness, the main dataset (`mvp_v1`, 1024 design points ×
> 10 repeats at Δt 0.005) and the data layer are done, and the models and training code are in
> place. Evaluation and results come next (WP5–WP6). There are no results yet.

## How it fits together

```
configs/design_*.yaml ──► bowling_uq.design ──► data/<id>/{sim_settings.json, inputs.jsonl, design.json}
                                                         │
                                Unity harness (Editor, edit-mode PhysX; one fresh physics scene per run)
                                                         │
                     data/<id>/{outputs.jsonl, manifest.json} ◄──┘
                                                         │
                   bowling_uq.data ──► models ──► evaluation ──► results/, figures/
```

- **Python owns all randomness.** Each input row is complete (nominal design point + realised
  noise), and the simulator is a deterministic function of it: re-running a row gives a
  bit-identical result.
- **Noise is named and physical.** Bowler release scatter, pin spot and mass tolerance, and
  optionally lane oil (plan §4.2). The outcome spread is "the distribution under noise model N".
- **Datasets are immutable.** A change to settings or the scene means a new dataset id.

## Known simulator limitations

- **No kickback plates.** Each trial clones the lane's static colliders, and there are no side
  walls at the pin deck, so corner pins never benefit from the rebounds that take out the 7 and
  10 on a real lane. Together with the light 10 lb ball this holds the strike rate down to ≈
  1.3% even for pocket hits (they mostly leave the 7 and/or 10). This is noted as a **limitation
  of `mvp_v1`**: the gutters and the deck walls will be reworked in the scene and the dataset
  regenerated under a new id. P(strike) metrics in the evaluation are weak in the meantime;
  the pre-registration already predicts this. The ball-in-gutter behaviour is the harness's
  removal rule, not real gutters — the lane is narrower than a regulation guttered lane.
- **Δt 0.005 s.** Ball trajectory errors are far below the release noise, but the pin cascade is
  chaotic: the same input re-run with a different converged time step agrees only ≈ 60% run for
  run. The evaluation therefore treats pinfall distributions, not individual runs.

## Pre-registration

[`prereg.md`](prereg.md) was committed as `6f2c856` — before the first training run on
`mvp_v1`. It fixes the evaluation matrix (splits, seeds, training sizes), the expected model
rankings and three falsifiable predictions.

## Setup

Python 3.12. The CPU build of torch comes from the PyTorch index:

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (bash: source .venv/Scripts/activate); Linux/macOS: .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -c "import torch, scipy; print(torch.__version__, torch.get_num_threads())"
```

All dependencies are pinned in `pyproject.toml`. Each pin was the newest release at least 7 days
old at the time it was pinned.

## Usage

```bash
# Design a dataset (Sobol design points x seeded repeats); refuses to overwrite.
python -m bowling_uq.design configs/design_mvp.yaml

# Run it in Unity (Editor closed), from the exeu6 project:
#   Unity.exe -batchmode -nographics -projectPath <exeu6> \
#     -executeMethod ExeudVR.BowlingSim.EditorTools.BowlingSimBatch.Run -simData <this repo>/data/<id>
# or from the Editor menu: ExeudVR/BowlingSim/Run dataset…

# Without Unity: the toy simulator writes a schema-identical outputs.jsonl (development only).
python -m bowling_uq.toy data/<id>

# Train the small CI smoke matrix on data/sample.
python -m bowling_uq.train configs/train_smoke.yaml

# Report the dt convergence study from the dt_study_*/dt_spread_* datasets.
python -m bowling_uq.dtstudy

# Load
python -c "from bowling_uq import data; df = data.load_dataset('data/sample'); print(data.summary(df))"

# Checks
ruff check . && ruff format --check . && pytest
```

## Layout

| Path | What |
|---|---|
| `src/bowling_uq/schema.py` | Row types for `inputs.jsonl` / `outputs.jsonl`, strict like the C# reader |
| `src/bowling_uq/design.py` | Sobol design, noise models, dataset writer |
| `src/bowling_uq/data.py` | Join, per-design aggregation, splits by design point, normalisation |
| `src/bowling_uq/losses.py` | Gaussian and mixture NLL/CRPS, categorical NLL, RPS, Brier |
| `src/bowling_uq/models/` | M0 marginal, M2 MLP, M3 exact GP and M5 ensemble emulators |
| `src/bowling_uq/train.py` | Config-driven training matrix and validation/test prediction export |
| `src/bowling_uq/dtstudy.py` | Δt convergence and noise-spread analysis (WP2.1) |
| `src/bowling_uq/seeding.py` | `seed_everything`, and keyed generators `rng_for(seed, *keys)` |
| `src/bowling_uq/physics_prior.py` | Closed-form two-zone skid → roll model (agrees with the harness to ≈ 4 mm RMS in entry_x) |
| `src/bowling_uq/toy.py` | Toy simulator: the prior plus a made-up pinfall, for development only |
| `configs/` | Design and training configs; `sim_settings_default.json` is written by the Unity harness |
| `prereg.md` | Pre-registration for the main-dataset training and evaluation |
| `data/sample/` | Small committed dataset produced by the harness (CI) |
| `unity/Sim/` | Snapshot of the Unity harness C# (`unity/SNAPSHOT.md` records the source commit); built and run in the ExeudVR project |
| `scripts/` | `snapshot_unity.py` (refreshes `unity/` at milestones), sample helpers |
| `tests/` | pytest: schema contract on real harness output, design reproducibility, splits, seeding, prior |

## Data contract (summary)

All units are SI. Lane frame: +z down the lane from the release line, +x to the bowler's right,
+y up. `theta` is in rad (+ aims to +x), and `omega_z` is in rad/s (+ hooks to −x, for a
right-handed bowler). Deck arrays are indexed by pin number − 1. In `pin_mask`, bit (n − 1) set
means pin n is down. `entry_x` and `entry_angle` are null when the ball never reaches the
head-pin plane (a gutter). `entry_extrapolated` marks entries taken from the last state before
the first pin contact.

## Licence

MIT, see [LICENSE](LICENSE).
