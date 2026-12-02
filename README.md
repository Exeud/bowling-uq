# bowling-uq

Emulators with calibrated uncertainty for a PhysX tenpin bowling simulator.

The simulator is the bowling lane of the ExeudVR WebXR project (Unity 6, PhysX), driven by a
deterministic harness. This repository is the Python side. It designs simulator runs, loads the
results, and trains and evaluates emulators. For a release (ball speed, position, height, angle
and spin), each emulator returns a **calibrated distribution over outcomes** in one query:

- **T-A trajectory:** release → (entry_x, entry_angle) at the head pin;
- **T-B pinfall:** release → a distribution over pins down (0–10), and P(strike).

The simulator is cheap, so simulator calls are treated as a budget. The emulator's value is that
one query gives the outcome *distribution*. To get that from the simulator takes k perturbed runs,
which a live game cannot do at release time. All claims here are about emulating **this
simulator**, not real bowling.

**Headline (dataset `mvp_v1`, 1024 design points × 10 repeats, 3 seeds).**
- On T-A in distribution, the three learned emulators reach the aleatoric floor: RMSE 70 mm /
  0.37°, against an RMS repeat spread of 69 mm / 0.36°. They are calibrated marginally (90%
  intervals cover 90–92%).
- Calibration that depends on the noise level separates the models. M5's heteroscedastic ensemble
  covers 90–93% in every noise tercile. The homoscedastic M2 and M3 over-cover where the noise is
  low (97%) and under-cover where it is high (86–87%) (T2).
- Extrapolation to faster throws breaks the neural models. The ensemble's 90% interval for entry
  angle covers 54% (the single MLP's covers 60%). The GP keeps 85% on average, but not on every
  seed.
- On T-B, every learned model beats the marginal baseline clearly (log score 1.59 vs 2.06). The
  ensemble beats the single network by only 0.006 nats. Strike calibration cannot be assessed at
  a 1% strike rate (a pre-registered negative result).

## How it fits together

```
 Python (this repo)                                    Unity (ExeudVR project; snapshot in unity/Sim)
 ──────────────────                                    ───────────────────────────────────────────────
 configs/design_*.yaml
        │
 bowling_uq.design  ──► data/<id>/sim_settings.json ─┐
  (Sobol + noise,       data/<id>/inputs.jsonl ──────┤
   seeded)                                           ▼
                                        BowlingSimBatch / menu  (Editor, edit-mode physics)
                                           LaneRig ─ SimRunner ─ TrialObserver ─ PinCounter
                                           LaneSurface (oil pattern via contact modification)
                                                     │
                       data/<id>/outputs.jsonl ◄─────┤
                       data/<id>/manifest.json ◄─────┘
        │
 bowling_uq.data ─► train ─► evaluate ─► results/*.csv ─► figures/*.png, make_tables ─► this README
```

- **The simulator is a deterministic function.** f(release, perturbation) → outcome. Each input
  row is complete (the nominal design point plus the realised noise), and re-running a row gives a
  bit-identical result. Every trial runs in a fresh PhysX scene, because that is the only setting
  in which enhanced determinism held across passes and trial order.
- **Python owns all randomness.** The noise is named and physical: bowler release scatter (σ_v
  0.1 m/s, σ_x 10 mm, σ_h 10 mm, σ_θ 0.2°, σ_ω 1 rad/s), plus pin spot (σ 3 mm) and pin mass
  (U(1.53, 1.64) kg) tolerance. The outcome spread is "the distribution under noise model
  `both`", not intrinsic randomness.
- **The oil pattern is a function, not geometry.** There is one seamless lane collider. Friction
  and restitution are set per contact point from μ(z): μ_oil = 0.04 for the first 12.44 m, then
  μ_dry = 0.20, and e = 0.12 throughout. Ball–lane friction is applied by the harness as isotropic
  Coulomb friction (see *Engineering findings*).
- **Datasets are immutable.** A change to the settings or the scene means a new dataset id.

## Dataset

`mvp_v1`: 1024 Sobol design points × 10 repeats under noise `both`, at Δt = 0.005 s (chosen by the
Δt study, [`results/dt_study.md`](results/dt_study.md)). There were 0 errors and 7 timeouts; the
run took 796 s in Unity (78 ms per trial).

| Input | Range |
|---|---|
| v | 6–10 m/s |
| x₀ | 0 to 0.40 m (right half; right-handed bowler) |
| h₀ | 0.10–0.20 m |
| θ | *aimed*: the Sobol coordinate is a target entry_x ∈ [−0.35, 0.45] m, and θ is solved from a closed-form two-zone skid → roll model (clipped to ±3°) |
| ω_z | 0–30 rad/s (positive hooks left) |

91% of runs reach the head-pin plane, 8.8% are gutters and 1.3% are strikes. pins_down has a gutter
spike at 0 and a mode at 6. Emulator inputs are the **nominal** release; the targets are the
realised outcomes of its repeats.

## Evaluation protocol

Fixed in [`prereg.md`](prereg.md) before any model saw `mvp_v1` (commit `6f2c856`):

- **Models.** M0 (marginal baseline); M2 (MLP 2 × 64, with a validation-fitted constant variance on
  T-A and softmax on T-B); M5 (deep ensemble, K = 5, heteroscedastic Gaussian heads on T-A and
  categorical heads on T-B); M3 (exact GP, ARD RBF, hand-rolled in PyTorch, on T-A only, with one GP
  per output fitted on a seeded subsample of ≤ 1000 rows).
- **Splits** are by design point, so the repeats of a point never straddle splits. IID is 70/15/15.
  OOD-speed holds out v ≥ 9 m/s (25% of the design points). Training sizes are 50, 200 and all
  design points, nested. Seeds are 0, 1 and 2; each seed sets the split, the subsample and the
  initialisation.
- **Metrics** ([`metrics.py`](src/bowling_uq/metrics.py), all on test rows). T-A: RMSE; NLL and
  CRPS (closed form for mixtures); central coverage from the PIT; regression ECE; mean predictive
  σ. T-B: log score, RPS, mode accuracy, MAE of the median, entropy, strike Brier and ECE, and
  KL(empirical repeats ‖ prediction) per design point.
- **Conditional coverage** (T2) bins rows by a noise-level key that is the same for every model.
  The first key is M5's predicted σ. The second is the std of the *other* repeats of the row's
  design point. The key must not depend on the row's own residual. We first binned on the
  in-sample repeat std, and that showed a strong effect (98% / 83% for M2) that is an artefact:
  high-std bins select rows with large residuals. `tests/test_metrics.py` checks that the
  leave-one-out key gives 90% in every bin for a calibrated predictor, while the in-sample key
  does not.

The full matrix is 126 runs (T-A: 4 models, T-B: 3 models; × 2 splits × 3 sizes × 3 seeds). It took
17 min on a laptop CPU.

## Results

Cells are mean ± std over the 3 seeds. Figures pool the test rows of the 3 seeds.

<!-- tables:start -->

### T1a: Task A entry_x (mm), all training data

| split | model | RMSE | CRPS | NLL | 90% cov | PIT-ECE | mean σ |
|---|---|---|---|---|---|---|---|
| IID | M0 | 236.1 ± 9.6 | 137.7 ± 6.5 | -0.022 ± 0.044 | 91.5 ± 1.9 | 0.048 ± 0.004 | 227.8 ± 1.5 |
| IID | M2 | 70.4 ± 2.6 | 39.6 ± 1.4 | -1.233 ± 0.033 | 91.1 ± 2.0 | 0.013 ± 0.004 | 72.1 ± 3.4 |
| IID | M3 | 71.0 ± 2.8 | 40.0 ± 1.6 | -1.224 ± 0.041 | 89.9 ± 2.3 | 0.017 ± 0.005 | 70.3 ± 1.8 |
| IID | M5 | 70.3 ± 2.4 | 39.5 ± 1.4 | -1.244 ± 0.033 | 90.8 ± 0.7 | 0.013 ± 0.003 | 71.0 ± 0.9 |
| OOD speed | M0 | 238.0 ± 0.4 | 138.6 ± 0.4 | -0.013 ± 0.003 | 89.6 ± 0.8 | 0.050 ± 0.003 | 224.7 ± 2.6 |
| OOD speed | M2 | 66.6 ± 0.5 | 37.8 ± 0.3 | -1.279 ± 0.005 | 93.2 ± 0.7 | 0.036 ± 0.023 | 74.1 ± 1.4 |
| OOD speed | M3 | 71.4 ± 2.9 | 40.6 ± 1.6 | -1.205 ± 0.030 | 93.6 ± 1.1 | 0.075 ± 0.042 | 80.6 ± 1.2 |
| OOD speed | M5 | 66.4 ± 0.3 | 37.7 ± 0.2 | -1.278 ± 0.006 | 86.6 ± 0.7 | 0.025 ± 0.007 | 60.1 ± 0.8 |

### T1b: Task A entry_angle (deg), all training data

| split | model | RMSE | CRPS | NLL | 90% cov | PIT-ECE | mean σ |
|---|---|---|---|---|---|---|---|
| IID | M0 | 2.009 ± 0.105 | 1.141 ± 0.055 | -1.929 ± 0.046 | 91.7 ± 1.9 | 0.034 ± 0.009 | 2.100 ± 0.014 |
| IID | M2 | 0.368 ± 0.015 | 0.204 ± 0.007 | -3.627 ± 0.039 | 91.7 ± 1.1 | 0.019 ± 0.014 | 0.381 ± 0.011 |
| IID | M3 | 0.370 ± 0.015 | 0.206 ± 0.006 | -3.622 ± 0.039 | 90.9 ± 0.1 | 0.015 ± 0.006 | 0.372 ± 0.004 |
| IID | M5 | 0.368 ± 0.015 | 0.203 ± 0.007 | -3.651 ± 0.056 | 92.1 ± 0.6 | 0.012 ± 0.004 | 0.384 ± 0.006 |
| OOD speed | M0 | 1.930 ± 0.028 | 1.109 ± 0.016 | -1.956 ± 0.012 | 95.8 ± 0.3 | 0.222 ± 0.004 | 2.197 ± 0.011 |
| OOD speed | M2 | 0.824 ± 0.029 | 0.510 ± 0.028 | -2.181 ± 0.342 | 59.5 ± 6.6 | 0.346 ± 0.017 | 0.445 ± 0.045 |
| OOD speed | M3 | 0.609 ± 0.171 | 0.343 ± 0.105 | -3.131 ± 0.387 | 84.6 ± 13.9 | 0.128 ± 0.159 | 0.509 ± 0.051 |
| OOD speed | M5 | 0.634 ± 0.038 | 0.400 ± 0.033 | -1.983 ± 0.633 | 54.2 ± 5.0 | 0.328 ± 0.019 | 0.301 ± 0.020 |

RMSE, CRPS and mean σ in mm / deg; NLL in SI units (m, rad); coverage in %.

### T2: Task A, 90% coverage in low / mid / high noise terciles (IID, all data)

| model | entry_x: by M5 σ | entry_x: by repeat σ (LOO) | entry_angle: by M5 σ | entry_angle: by repeat σ (LOO) |
|---|---|---|---|---|
| M0 | 85 ± 3 / 95 ± 3 / 94 ± 3 | 88 ± 2 / 92 ± 4 / 94 ± 2 | 99 ± 0 / 95 ± 2 / 81 ± 4 | 96 ± 3 / 93 ± 4 / 86 ± 3 |
| M2 | 94 ± 1 / 91 ± 2 / 88 ± 3 | 90 ± 2 / 92 ± 3 / 91 ± 2 | 97 ± 1 / 91 ± 1 / 87 ± 4 | 95 ± 1 / 91 ± 0 / 89 ± 5 |
| M3 | 93 ± 1 / 91 ± 2 / 86 ± 3 | 89 ± 2 / 91 ± 3 / 89 ± 2 | 97 ± 2 / 89 ± 1 / 86 ± 2 | 95 ± 1 / 91 ± 2 / 87 ± 3 |
| M5 | 90 ± 1 / 90 ± 1 / 92 ± 1 | 89 ± 2 / 92 ± 2 / 91 ± 1 | 92 ± 2 / 91 ± 1 / 93 ± 2 | 93 ± 1 / 92 ± 1 / 91 ± 2 |

Rows are binned by a noise-level key that is the same for every model: M5's predicted σ on the same test rows, or the std of the *other* repeats of the row's design point (leave-one-out, so the key is independent of the row's own residual; noisier, since it uses 9 repeats).

### T3: Task B, all training data

| split | model | log score | RPS | mode acc % | MAE (pins) | entropy | KL(emp‖pred) | strike Brier | strike ECE | max P(strike) | strike rate % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IID | M0 | 2.060 ± 0.009 | 0.133 ± 0.003 | 24.3 ± 1.3 | 1.829 ± 0.038 | 2.083 ± 0.004 | 0.828 ± 0.012 | 0.010 ± 0.001 | 0.004 ± 0.001 | 0.014 ± 0.001 | 1.0 ± 0.1 |
| IID | M2 | 1.594 ± 0.028 | 0.081 ± 0.002 | 37.8 ± 0.1 | 1.151 ± 0.017 | 1.564 ± 0.031 | 0.362 ± 0.020 | 0.010 ± 0.001 | 0.006 ± 0.005 | 0.169 ± 0.124 | 1.0 ± 0.1 |
| IID | M5 | 1.589 ± 0.026 | 0.081 ± 0.002 | 37.7 ± 0.8 | 1.144 ± 0.016 | 1.563 ± 0.029 | 0.357 ± 0.018 | 0.010 ± 0.001 | 0.003 ± 0.005 | 0.106 ± 0.030 | 1.0 ± 0.1 |
| OOD speed | M0 | 2.140 ± 0.002 | 0.129 ± 0.001 | 25.2 ± 0.0 | 1.626 ± 0.000 | 2.065 ± 0.005 | 0.887 ± 0.002 | 0.030 ± 0.000 | 0.023 ± 0.000 | 0.008 ± 0.000 | 3.1 ± 0.0 |
| OOD speed | M2 | 1.666 ± 0.015 | 0.078 ± 0.000 | 36.5 ± 1.9 | 1.112 ± 0.015 | 1.556 ± 0.032 | 0.413 ± 0.015 | 0.030 ± 0.000 | 0.009 ± 0.004 | 0.139 ± 0.043 | 3.1 ± 0.0 |
| OOD speed | M5 | 1.668 ± 0.015 | 0.078 ± 0.000 | 35.9 ± 0.5 | 1.110 ± 0.011 | 1.560 ± 0.029 | 0.414 ± 0.015 | 0.030 ± 0.000 | 0.010 ± 0.005 | 0.198 ± 0.048 | 3.1 ± 0.0 |

### T4: Data efficiency

| split | model | CRPS entry_x (mm) n=50 | CRPS entry_x (mm) n=200 | CRPS entry_x (mm) n=all | CRPS entry_angle (deg) n=50 | CRPS entry_angle (deg) n=200 | CRPS entry_angle (deg) n=all | T-B log score n=50 | T-B log score n=200 | T-B log score n=all |
|---|---|---|---|---|---|---|---|---|---|---|
| IID | M0 | 138.5 ± 5.1 | 137.7 ± 7.6 | 137.7 ± 6.5 | 1.187 ± 0.081 | 1.147 ± 0.061 | 1.141 ± 0.055 | 2.076 ± 0.007 | 2.065 ± 0.007 | 2.060 ± 0.009 |
| IID | M2 | 42.0 ± 1.8 | 40.1 ± 1.5 | 39.6 ± 1.4 | 0.254 ± 0.009 | 0.218 ± 0.009 | 0.204 ± 0.007 | 1.995 ± 0.045 | 1.651 ± 0.023 | 1.594 ± 0.028 |
| IID | M3 | 40.9 ± 1.6 | 40.1 ± 1.4 | 40.0 ± 1.6 | 0.221 ± 0.004 | 0.208 ± 0.006 | 0.206 ± 0.006 | — | — | — |
| IID | M5 | 42.7 ± 2.4 | 39.8 ± 1.5 | 39.5 ± 1.4 | 0.242 ± 0.013 | 0.213 ± 0.007 | 0.203 ± 0.007 | 1.997 ± 0.036 | 1.641 ± 0.033 | 1.589 ± 0.026 |
| OOD speed | M0 | 140.0 ± 2.0 | 139.2 ± 1.2 | 138.6 ± 0.4 | 1.185 ± 0.085 | 1.116 ± 0.075 | 1.109 ± 0.016 | 2.152 ± 0.046 | 2.122 ± 0.009 | 2.140 ± 0.002 |
| OOD speed | M2 | 52.5 ± 6.6 | 38.4 ± 1.2 | 37.8 ± 0.3 | 0.370 ± 0.079 | 0.385 ± 0.082 | 0.510 ± 0.028 | 2.200 ± 0.142 | 1.814 ± 0.085 | 1.666 ± 0.015 |
| OOD speed | M3 | 48.5 ± 5.0 | 42.8 ± 3.9 | 40.6 ± 1.6 | 0.528 ± 0.042 | 0.413 ± 0.049 | 0.343 ± 0.105 | — | — | — |
| OOD speed | M5 | 51.0 ± 15.0 | 39.1 ± 0.9 | 37.7 ± 0.2 | 0.414 ± 0.129 | 0.347 ± 0.059 | 0.400 ± 0.033 | 2.214 ± 0.126 | 1.792 ± 0.064 | 1.668 ± 0.015 |

### T5: Cost (IID, all data)

| task | model | train s | params | predict µs/query |
|---|---|---|---|---|
| A | M0 | 0 ± 0 | 4 ± 0 | 0.0 ± 0.0 |
| A | M2 | 6 ± 1 | 4674 ± 0 | 0.4 ± 0.0 |
| A | M3 | 42 ± 0 | 14 ± 0 | 40.3 ± 9.3 |
| A | M5 | 25 ± 7 | 24020 ± 0 | 2.3 ± 0.2 |
| B | M0 | 0 ± 0 | 11 ± 0 | 0.0 ± 0.0 |
| B | M2 | 4 ± 0 | 5259 ± 0 | 0.4 ± 0.0 |
| B | M5 | 23 ± 2 | 26295 ± 0 | 2.5 ± 0.2 |

### T6: Pre-registered rankings

| cell | expected | observed (main score) | matches | expected pairs: seeds won, paired Δ |
|---|---|---|---|---|
| (T-A, IID, n=all) | M5 > M3 > M2 > M0 | M5 (-4.9) > M2 (-4.86) > M3 (-4.85) > M0 (-1.95) | no | M5<M3 3/3, Δ -0.050 ± 0.011; M3<M2 0/3, Δ +0.015 ± 0.010; M2<M0 3/3, Δ -2.910 ± 0.016 |
| (T-A, IID, n=50) | M3 > M5 > M2 > M0 | M3 (-4.75) > M2 (-4.6) > M5 (-4.59) > M0 (-1.9) | no | M3<M5 3/3, Δ -0.164 ± 0.114; M5<M2 1/3, Δ +0.006 ± 0.108; M2<M0 3/3, Δ -2.691 ± 0.017 |
| (T-A, OOD speed, n=all) | M3 ≥ M5 > M2 > M0 | M3 (-4.34) > M2 (-3.46) > M5 (-3.26) > M0 (-1.97) | no | M3<M2 3/3, Δ -0.877 ± 0.692; M5<M2 1/3, Δ +0.199 ± 0.344; M2<M0 3/3, Δ -1.490 ± 0.350 |
| (T-B, IID, n=all) | M5 > M2 > M0 | M5 (1.59) > M2 (1.59) > M0 (2.06) | yes | M5<M2 3/3, Δ -0.006 ± 0.003; M2<M0 3/3, Δ -0.465 ± 0.022 |

Main score (lower is better): T-A, the NLL of entry_x plus the NLL of entry_angle (SI units); T-B, the log score. Δ is the per-seed difference (better − worse model on the same split), mean ± std over the 3 seeds. CRPS per target is in T1.

<!-- tables:end -->

### Figures

| | |
|---|---|
| ![coverage](figures/coverage_curve.png) | ![pit](figures/pit_hist.png) |
| **Coverage vs nominal level.** In distribution, every learned model is on the diagonal. In OOD speed, the entry_angle coverage of M2 and M5 collapses. | **PIT histograms.** In OOD speed, the entry_angle PIT piles up near 0: the observed angles fall below the predicted lower tail. |
| ![reliability](figures/reliability_strike.png) | ![efficiency](figures/data_efficiency.png) |
| **Strike reliability.** Almost every prediction is below 0.1. The bins above 0.1 hold 10–80 rows and 1–4 strikes. | **Data efficiency.** On T-A the GP is best at n = 50. On T-B, 50 design points are not enough to beat the marginal out of distribution. |
| ![map](figures/calibration_map.png) | ![pinfall](figures/pinfall_examples.png) |
| **Calibration map over (x₀, θ),** as log(predicted σ / repeat σ) per test design point. | **Pinfall examples.** Top: the test points with the broadest repeat histograms. Bottom: the points where M5's KL to the repeats is largest. |

The Δt study is in [`results/dt_study.md`](results/dt_study.md) and
![dt study](figures/dt_study.png).

### Pre-registration: what held

**Rankings (T6).** M0 is last everywhere, as expected. Among the learned models the pre-registered
orders mostly fail, and the margins are small:
- **IID, all data.** M5 is best on all 3 seeds, but by only 0.05 nats. M2 beats M3 by 0.015 nats
  (3/3 seeds), so the predicted M3 > M2 does not hold. All three learned models are effectively
  tied.
- **IID, n = 50.** The GP wins as predicted (3/3 seeds, −0.16 nats). M5 and M2 are tied (1/3 seeds).
- **OOD speed.** M3 is clearly best on the summed NLL, which is driven by entry_angle. M5 is *not*
  better than M2 (1/3 seeds). On entry_x CRPS alone, the order is reversed: M5 and M2 are best and
  M3 is worst.
- **T-B.** M5 > M2 > M0 holds on all 3 seeds, but the M5–M2 margin is 0.006 nats.

**Prediction 1 (conditional calibration): supported, with a modest effect.** M2 and M3 have
marginal 90% coverage within ±3 points (89.9–91.7%). Binned by M5's σ they cover 93–97% in the
low-noise tercile and 86–88% in the high-noise tercile. The effect is clearer on entry_angle than
on entry_x. M5 stays within 90–93% in every tercile, inside the predicted ±5 points. The
leave-one-out key agrees on entry_angle. On entry_x it is flat for every model, because a 9-repeat
std is a noisy key.

**Prediction 2 (OOD uncertainty): falsified as stated, but the predicted failure happened on the
other output.** On entry_x, M5's OOD coverage is 86.6%, not below 80%, and M3's is 93.6% (≥ 85%,
as predicted). On entry_angle, M5 covers **54%** and M2 covers 60%, while M3 covers 85 ± 14%. The
ensemble members agree while they extrapolate, just as predicted, but the failure shows on the
angle.

**Prediction 3 (strike is the negative result): held.** Strike ECE is 0.003–0.006 for every model,
and M0 (0.004) beats M2 (0.006). The strike Brier score is 0.010 for all three, which is the base
rate. No bin above P = 0.1 has more than 4 strikes. The pinfall scores (log score, RPS) are the
informative T-B result.

## Failure analysis

1. **Extrapolation in speed: confident and biased on entry angle (M2, M5).** On the OOD-speed test
   set the MLPs' angle error is a bias, not noise. For M5 the mean residual is −0.42 to −0.50°
   overall, −0.2° just past the training edge (v < 9.5) and −0.7° beyond it. The predictive σ
   (0.30°) stays at the in-distribution aleatoric level. The ensemble members share the same
   inductive bias, so their disagreement does not grow. More data makes this *worse* for M2 (OOD
   angle CRPS 0.37° at n = 50, 0.51° at all data): a better-fitted network extrapolates more
   confidently. The GP mostly reverts and widens: it is near-unbiased on seeds 0 and 1. On seed 2
   it is biased like the MLPs (−0.58°), hence its ±14-point coverage spread. Its OOD protection
   depends on the fitted length-scales and is not guaranteed.
2. **Homoscedastic heads are locally miscalibrated (M2, M3).** This is Prediction 1. With a single
   σ, the model over-covers the low-noise designs and under-covers the high-noise ones (T2), while
   marginal coverage and ECE look perfect. Only a per-noise-level view shows it. The per-design
   calibration map shows no large coherent region of over- or under-confidence in (x₀, θ). One
   cluster is the designs at the θ = +3° clip limit, where the aimed target was out of reach: there
   M2 and M3 are over-confident on entry_angle.
3. **Strike probability is unlearnable here (negative result).** The lane clone has no kickback
   plates, so pocket hits mostly leave the 7 or the 10, and strikes are 1.0% of IID test runs.
   Every model, including the input-independent marginal, gets a strike ECE near zero and the same
   Brier score. These metrics measure the base rate, not skill. A reliability diagram would need
   many more positives above P = 0.1 than this dataset has.
4. **Pinfall is multimodal and only 10 repeats are seen per point.** The categorical heads can
   represent multimodality. In practice M2 and M5 put mass on adjacent counts, where the repeats are
   bimodal (gutter or 0–1 versus 3; 3 versus 6 or a strike; bottom row of the pinfall figure). Mean
   KL(repeats ‖ M5) is 0.36 nats against 0.83 for M0. A 10-sample histogram is itself some way from
   its source distribution: the expected KL is about (K − 1)/2k, or ≈ 0.25 nats for K ≈ 6 occupied
   classes. Most of the 0.36 is therefore sampling noise in the repeats, and with this dataset it
   cannot be told whether the models resolve the modes. T-B at n = 50 is a second negative result. Out of
   distribution, M2 and M5 (log score 2.20–2.21) are worse than the marginal M0 (2.15), because 500
   rows of a chaotic 11-class target are too few to learn input dependence.
5. **The pin cascade is chaotic: an irreducible floor.** The Δt study (assessment F20) found that
   the same input re-run with a different converged time step gives the same pinfall in only ≈ 60%
   of runs, even between 0.00125 and 0.0025 s. Only the pinfall *distribution* converges. That is
   why T-B is scored as a distribution against repeats, and why "accuracy" (mode accuracy 38%) is
   not a meaningful target.

### Engineering findings (simulator)

- **Seam artefact at the oil line.** The lane was first built from two colliders, oiled and dry,
  that met at the oil line. With speculative contacts the ball struck the internal edge and was
  thrown upwards. Overlapping the colliders removed the kick, but the dry shape kept generating
  contacts over the oil. **Fix:** one seamless collider per lane, with the oil pattern applied per
  contact point in `Physics.ContactModifyEvent`. The surface probes confirm it: effective μ is
  0.0400 / 0.2000 (0.0% error), the drop restitution is 0.119, and there is no vertical impulse
  crossing the oil line.
- **PhysX friction is a per-axis clamp, not a Coulomb cone.** With side spin, PhysX's lateral
  friction was ≈ μN whatever the slip direction (2.9× the Coulomb value at ω_z = 10 rad/s), so the
  hook saturated on the oil and every strong hook went into the gutter. **Fix:** zero PhysX
  friction on ball–lane contacts and apply isotropic Coulomb friction in the harness. The probe then
  matches Coulomb to within 0.1%.
- **Determinism needs a fresh physics scene per trial.** Teleport-resetting the pins reproduced
  only 3 out of 20 inputs bit-identically. Re-instantiating them in the open scene also drifted at
  the last bit, which pin chaos amplifies. A fresh preview scene per trial, with the lane's 11
  static colliders cloned in, is bit-identical across passes, trial order and fresh runners, and it
  is faster.
- **The design box, not the physics, caused the early gutter rate.** At ±3° over 18 m the lateral
  drift is almost the full lane width. The sign of θ predicted the exit side in 29 of 31 gutters.
  The aimed box (θ solved from the closed-form prior for a target entry_x) cut gutters from 65% to
  9%.

## Known simulator limitations

- **No kickback plates.** Each trial clones the lane's static colliders, and there are no side
  walls at the pin deck. Corner pins therefore never get the rebounds that take out the 7 and 10 on
  a real lane. With the light 10 lb ball, this holds the strike rate at ≈ 1.3% even for pocket hits
  (they mostly leave the 7 and/or the 10). This is a **limitation of `mvp_v1`**. The gutters and the
  deck walls will be reworked in the scene and the dataset regenerated under a new id. The
  ball-in-gutter behaviour comes from the harness's removal rule, not from real gutters; the lane is
  narrower than a regulation guttered lane.
- **Δt 0.005 s.** Ball-trajectory errors are far below the release noise, but the pin cascade is
  chaotic (failure 5).
- **One oil pattern, one ball, a right-handed bowler.** μ_oil, μ_dry, the oil length and the ball
  mass are fixed. Lateral oil profiles, lane-condition noise, and forward-roll or tilt spin
  components are phase-2 inputs.

## Reproduce

The dataset `data/mvp_v1` (17 MB) comes from the Unity harness. Download it as
[`mvp_v1.zip`](https://github.com/Exeud/bowling-uq/releases/download/v0.1.0/mvp_v1.zip)
(4.8 MB, a release asset of `v0.1.0`) and unzip it into `data/` so that `data/mvp_v1/outputs.jsonl`
exists. Unity is not needed to rebuild every number and figure from it:

```bash
scripts/reproduce.sh          # or: pwsh scripts/reproduce.ps1
#  = data check → python -m bowling_uq.train configs/train_mvp.yaml --force
#    → python -m bowling_uq.evaluate → python -m bowling_uq.figures → python scripts/make_tables.py
```

Every metric row in `results/metrics_*.csv` records the run's config, seed, training commit,
dataset hash, and the commit the evaluation ran at. `results/runs/` (predictions, ≈ 30 MB) is not
committed.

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

# Train (the CI smoke matrix on data/sample, or the full pre-registered matrix), then evaluate.
python -m bowling_uq.train configs/train_smoke.yaml
python -m bowling_uq.train configs/train_mvp.yaml
python -m bowling_uq.evaluate --runs results/runs/mvp --out results
python -m bowling_uq.figures
python scripts/make_tables.py     # results/tables.md, and the tables in this README

# Report the dt convergence study from the dt_study_*/dt_spread_* datasets.
python -m bowling_uq.dtstudy

# Checks
ruff check . && ruff format --check . && pytest
```

## Layout

| Path | What |
|---|---|
| `src/bowling_uq/schema.py` | Row types for `inputs.jsonl` / `outputs.jsonl`, strict like the C# reader |
| `src/bowling_uq/design.py` | Sobol design, noise models, dataset writer |
| `src/bowling_uq/data.py` | Join, per-design aggregation, splits by design point, normalisation |
| `src/bowling_uq/losses.py` | Gaussian and mixture NLL/CRPS, categorical NLL, RPS, Brier (training losses) |
| `src/bowling_uq/models/` | M0 marginal, M2 MLP, M3 exact GP and M5 ensemble emulators |
| `src/bowling_uq/train.py` | Config-driven training matrix and validation/test prediction export |
| `src/bowling_uq/metrics.py` | Evaluation metrics: mixture PIT/NLL/CRPS, coverage, ECE, binned coverage, RPS, KL to repeats |
| `src/bowling_uq/evaluate.py` | Runs → `results/metrics_*.csv`, `design_*.csv`, `summary_*.csv` |
| `src/bowling_uq/figures.py` | Coverage, PIT, strike reliability, calibration map, data efficiency, pinfall examples |
| `src/bowling_uq/dtstudy.py` | Δt convergence and noise-spread analysis |
| `src/bowling_uq/seeding.py` | `seed_everything`, and keyed generators `rng_for(seed, *keys)` |
| `src/bowling_uq/physics_prior.py` | Closed-form two-zone skid → roll model (agrees with the harness to ≈ 4 mm RMS in entry_x) |
| `src/bowling_uq/toy.py` | Toy simulator: the prior plus a made-up pinfall, for development only |
| `configs/` | Design and training configs; `sim_settings_default.json` is written by the Unity harness |
| `prereg.md` | Pre-registration for the main-dataset training and evaluation |
| `results/`, `figures/` | Evaluated tables and figures (committed); `results/runs/` holds predictions (not committed) |
| `data/sample/` | Small committed dataset produced by the harness (CI) |
| `unity/Sim/` | Snapshot of the Unity harness C# (`unity/SNAPSHOT.md` records the source commit); built and run in the ExeudVR project |
| `scripts/` | `reproduce.sh` / `.ps1`, `make_tables.py`, `snapshot_unity.py`, sample helpers |
| `tests/` | pytest: schema contract on real harness output, design, splits, seeding, prior, losses, models, metrics, evaluation pipeline |

## Data contract (summary)

All units are SI. Lane frame: +z down the lane from the release line, +x to the bowler's right,
+y up. `theta` is in rad (+ aims to +x), and `omega_z` is in rad/s (+ hooks to −x, for a
right-handed bowler). Deck arrays are indexed by pin number − 1. In `pin_mask`, bit (n − 1) set
means pin n is down. `entry_x` and `entry_angle` are null when the ball never reaches the
head-pin plane (a gutter). `entry_extrapolated` marks entries taken from the last state before
the first pin contact.

## Use of AI tools

This project was built with AI coding agents under the author's direction. The agents wrote most of the C# harness, the Python package, the
tests and the drafts of this document. The author set the scope, made the design decisions (the
decision log lives in the project's planning documents), ran and watched the Unity Editor checks,
and reviewed the results. AI output was not taken on trust. It was checked against evidence that
does not depend on the model that wrote it:

- **Physics claims** were checked with probes in the simulator, not assumed: friction
  deceleration, drop restitution, the seam, the friction direction, and the landing hop. The
  per-axis friction clamp and the determinism failure were both found this way, against the
  agent's first assumption.
- **Determinism and data claims** were checked by re-running datasets bit-for-bit (from both the
  menu and the CLI), by strict schemas on both sides, and by a closed-form physics prior that the
  harness must match (≈ 4 mm RMS).
- **Maths** was checked by tests against independent references: scoring rules against numerical
  quadrature and torch distributions, gradients with `gradcheck`, the GP against a 1-D recovery
  test, and the metrics against synthetic predictors with known calibration. One check caught an
  agent-introduced methodological bias (in-sample noise binning, see *Evaluation protocol*) before
  any result was reported.
- **Result claims** were constrained by the pre-registration, which was committed before training.
  Where a prediction failed, this README says so.

## Licence

MIT, see [LICENSE](LICENSE).
