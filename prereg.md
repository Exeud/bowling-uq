# Pre-registration

Written before the first training run on the main dataset (`mvp_v1`). Its commit hash is cited in
the README. The only data seen at the time of writing: the Δt study (`dt_study_*`, `dt_spread_*`)
and the pilot (`pilot_v1`, 100 design points × 10 repeats, noise `both`). No model had been trained
on any of it.

## What the pilot showed (the basis for the predictions)

- **T-A is mostly signal, with heteroscedastic noise.** Over the repeats of one design point,
  release noise gives an entry_x spread of 51 / 70 / 94 mm (10th / 50th / 90th percentile across
  design points) and an entry-angle spread of 0.22 / 0.33 / 0.52°. The spread over the whole
  dataset is 229 mm and 2.0°, so about 10% of the entry_x variance is aleatoric, and its size
  changes by about 2× across the input space.
- **T-B is mostly noise.** Per-point pins_down standard deviation is 0.9 / 1.3 / 2.2 pins. Per-run
  pinfall agreement between two time steps that are both converged is about 60% (assessment
  F20). The pins_down histogram is broad, with a gutter spike at 0 (10%) and a mode at 6.
- **Strikes are rare (1.3%).** Pocket hits mostly leave the 7 and/or 10 pin.

## Fixed choices

- Inputs: the nominal release (v, x₀, h₀, θ, ω_z). Targets: the realised outcome of each run.
- OOD split: **speed**, v ≥ 9 m/s held out (25% of the design points). The test set is a
  region next to the training data, so it measures extrapolation in a smooth direction.
- Seeds 0, 1, 2. Each seed sets the IID split, the nested training subsample, and the model
  initialisation. Training sizes: 50, 200 and all design points.
- Headline metrics. T-A: Gaussian NLL and CRPS (mixture form for M5), 90% coverage. T-B: log
  score and RPS, plus ECE and Brier for strike.

## Expected ranking

| Task | Split | Expected order, best first (proper score) |
|---|---|---|
| T-A | IID, all data | M5 > M3 > M2 > M0 |
| T-A | IID, n = 50 | M3 > M5 > M2 > M0 |
| T-A | OOD speed | M3 ≥ M5 > M2 > M0 |
| T-B | IID, all data | M5 > M2 > M0 |

Reasoning. On T-A, the heteroscedastic head (M5) should beat the homoscedastic GP (M3) once there
is enough data, but the GP should win when data is scarce. M2 has one validation-fitted variance,
so it is honest on average but miscalibrated locally. On T-B, M2's softmax is already a
distribution, so it starts from a reasonable baseline, and ensembling (M5) mainly helps
calibration.

## Three predictions (falsifiable)

1. **Conditional calibration on T-A.** With all the data on the IID split, M3 and M2 reach their
   marginal 90% coverage within ±3 points. Binned by predicted spread, however, they are
   *over-covered where the noise is low and under-covered where it is high*. M5's binned
   coverage stays within ±5 points of 90% in every tercile.
2. **OOD uncertainty on T-A.** On the OOD-speed split, M5's 90% coverage for entry_x falls below
   80%: the ensemble members agree while they extrapolate. M3's falls by less, staying at or
   above 85%.
3. **Strike is the negative result.** With a strike rate of about 1–2%, no model's P(strike)
   reliability diagram has enough positive events in any bin above 0.1 to show calibration.
   Strike ECE looks small for every model, M0 included, because of the low base rate, and so does
   not separate the models. The pins_down distribution scores (log score, RPS) will be the
   informative T-B result.

## Known risks to these predictions

- The low strike rate is a simulator property. The likely cause is that the lane clone has no
  kickback plates (assessment, WP2.3 note). If the scene is changed, the dataset gets a new id and
  this file is amended in a new commit **before** that dataset is trained on.
