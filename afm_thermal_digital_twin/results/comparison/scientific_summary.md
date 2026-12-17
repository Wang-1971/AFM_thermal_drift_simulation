# Scientific Summary — Phase 1 AFM Thermal-Drift Digital Twin

**Scope.** A physics-based forward digital-twin prototype was implemented and
executed. All trajectories, sensor readings, reference surfaces, and images in
this summary are **synthetic model outputs**. Parameters are illustrative
effective values; no experimental calibration or validation is claimed.

## Headline result

A constant stage temperature does not imply thermal equilibrium, and absolute
drift is not the same thing as intra-frame image distortion. For the default
fast-heating protocol, the holder mean is 37.01 °C at the start of the 45 °C
hold and still rises to 44.86 °C by the end of the hold. The hidden frame and
scanner also continue warming during that plateau (frame 25.81 → 31.02 °C;
scanner 27.44 → 38.16 °C). Consequently, thermal relaxation proceeds during
the scan even though the stage set-point is constant.

Changing the heating ramp changes the *distribution* of drift in time. Slow
heating (600 s instead of 180 s) reduces intra-scan lateral drift from 48.51 to
12.36 nm and improves SSIM and feature localization, but produces slightly
larger residual Z error and marginally worse combined-image RMSE/MAE. Slower
heating is therefore not uniformly better.

## Why does drift continue after the stage reaches its target?

The holder regions, frame, and scanner are first-order states with different
effective time constants (35–150 s for the holders, 420 s for the frame, 210 s
for the scanner). At the end of heating, each state lags the ramp. Once the
stage is held at 45 °C, heat continues to flow into the slower holder regions
and into the hidden frame/scanner states. In the fast protocol the holder mean
changes by 7.85 K during the hold, while the frame and scanner change by 5.21
and 10.72 K respectively. Slow heating pre-warms these states more before the
hold (holder mean 42.07 °C at hold start) but does not eliminate relaxation:
its holder mean still changes by 2.88 K, and the hidden states still evolve.

This is a reduced-order phenomenological network. It is not a finite-element
heat-transfer calculation and does not resolve spatial temperature fields.

## Which thermal states dominate transient drift?

The holder-mean mode is the largest single contributor to all three axes over
the fast scan window. Its mean signed contributions are +153.1 nm (X), −85.1
nm (Y), and +12.8 nm (Z). For X and Y, however, the frame and scanner terms and
the directional modes largely oppose the mean term: on average the total is
+70.1 nm in X and only +3.7 nm in Y (individual contributions are tens of nm).
This cancellation is important: the instantaneous drift is a sum of modes with
different time constants, not a single exponential relaxation. The slow
protocol shows the same qualitative structure but a different balance: the
holder-mean and hidden-state contributions are larger at scan onset, while the
residual changes during the scan are smaller.

Contributions are effective because the coupling matrix is uncalibrated. In
particular, the frame/scanner coefficients are comparable to the holder-mean
coefficients and can dominate image error in the sensitivity analysis even
though those states are not measured by the holder sensors.

## Which directional differences contribute to lateral displacement?

The directional differences are spatial proxies:

- ΔT_EW (east minus west) peaks at +2.92 K in the fast protocol and is coupled
  primarily to X (+18 nm/K) and weakly to Y (−2 nm/K).
- ΔT_NS (north minus south) peaks at +5.11 K and is coupled primarily to Y
  (+14 nm/K), while its X coefficient is small (+2 nm/K).

Over the fast scan window the mean ΔT_EW contribution is −33.8 nm in X and
+3.8 nm in Y; ΔT_NS contributes +6.7 nm in X and +47.1 nm in Y. These two
modes are operationally useful descriptors of spatially asymmetric holder
warming, but they are in kelvin, not K/m. A K/m gradient would require an
explicit sensor separation, which this model does not assume.

## Under what conditions can drift reverse direction?

Reversals are common because the thermal modes have opposite signs in B and
different time constants. Different components therefore peak and decay at
different times, and their sum can change sign even while every individual
state relaxes monotonically. The fast protocol has two X velocity sign
reversals (at 321.6 s and 1093.5 s), five Y reversals, and two Z reversals
(230.9 s and 995.7 s). The slow protocol also produces reversals, shifted in
absolute time by the longer ramp. For example, Y switches direction near the
beginning of the scan in the fast protocol (181.6 s), which is a particularly
clear case of continuing relaxation during a constant-temperature hold.

The conditions are therefore: multiple modes with different time constants,
mixed-sign coupling coefficients, and a sign change in the sum of their
contributions. A single time constant or a one-sign coupling matrix would not
produce this behavior.

## How does XY drift alter feature geometry and positions?

Because pixels are acquired sequentially, a changing lateral displacement is
not a global image translation. It shears, stretches, and locally warps the
sampling grid. For the same static synthetic surface:

- Fast heating: mean feature-localization error 38.06 nm (maximum 46.11 nm),
  compared with a maximum intra-scan lateral displacement of 48.51 nm.
- Slow heating: mean feature-localization error 6.47 nm (maximum 8.58 nm),
  compared with 12.36 nm.

The image-space feature shifts follow the negative of the sampling drift, as
expected from `x_actual = x_nominal + δd_x`. This is a resolution-relevant
effect: the nominal pixel pitch is 5.21 nm, while the intra-scan drift is many
pixels.

## How does Z drift affect apparent topography?

Z drift adds an apparent height offset to every acquired pixel even though the
surface is unchanged. The intra-scan Z ranges are 2.95 nm (fast) and 2.56 nm
(slow), comparable to a substantial fraction of the 5–10 nm synthetic feature
heights. The image-only Z error is 0.934 nm RMSE for fast heating and 1.387 nm
for slow heating. The slow protocol has a smaller Z *range* but a larger
negative mean Z offset during the scan, which explains why its Z-only RMSE is
larger. Z drift is dominated by the hidden scanner coupling, with a secondary
frame contribution and a small direct holder-mean contribution.

## How does heating rate affect intra-scan distortion?

The slower protocol leaves the assembly much closer to thermal equilibrium at
scan onset. As a result:

- intra-scan lateral drift drops by 74.5 % (48.51 → 12.36 nm);
- maximum scan drift speed drops from 0.445 to 0.092 nm/s;
- feature-localization error drops from 38.06 to 6.47 nm;
- SSIM improves from 0.111 to 0.186.

However, absolute lateral displacement at scan onset is actually larger for
slow heating (58.18 vs 54.49 nm) because the longer ramp has had more time to
excite the slow hidden states. Combined-image RMSE (1.429 vs 1.397 nm) and MAE
(1.129 vs 0.987 nm) are slightly worse for slow heating. The decomposition
explains the split: fast-heating image error has a larger XY component
(XY-only RMSE 1.065 nm vs 0.369 nm), whereas slow-heating error has a larger
Z component (Z-only RMSE 1.387 nm vs 0.934 nm). Image RMSE is not a monotonic
function of drift magnitude, and SSIM emphasizes the improved geometric
alignment of the slow protocol. No single scalar metric captures all aspects
of image fidelity.

## Sensitivity to assumed parameters

A preliminary one-at-a-time ±20 % screen was run for all six thermal time
constants and all 15 coupling coefficients, for both protocols. The largest
effects among the reported metrics are:

- Fast protocol, intra-scan lateral drift: 13.9 % maximum change (τ_holder,1,
  −20 %); slow protocol: 42.2 % (τ_holder,3, −20 %). The slow metric is more
  sensitive because its baseline residual is small.
- Combined-image RMSE: up to 27.7 % (fast) and 28.6 % (slow) for a +20 % change
  in the scanner-to-Z coupling B_z,scanner.
- SSIM: up to 27.2 % (fast) and 45.5 % (slow) for individual coupling changes;
  hidden-state coupling is again prominent.
- Image RMSE and MAE are generally more sensitive to coupling coefficients
  than to thermal time constants in this screen, although some time-constant
  changes matter for lateral drift and feature localization.

This is a screening analysis for model-parameter dependence, not calibrated
uncertainty quantification: the ±20 % perturbation is arbitrary and
parameters were not jointly varied. The broad conclusion is that a
quantitative prediction from this twin requires experimental identification of
both thermal time constants and hidden-state couplings; the conclusions should
not be treated as immutable properties of the real instrument.

## What experimental measurements would be necessary to calibrate it?

1. Calibrated stage and four holder temperature time series across multiple
   heating/cooling rates and repeated cycles, to identify time constants,
   gains, sensor biases, noise, and contact/placement effects.
2. Independent information on the hidden frame and scanner temperatures (or
   validated proxies). Holder data alone may not separate their gains and time
   constants from the coupling coefficients.
3. Direct relative tip–sample displacement measurements over time: stable
   fiducial features in repeated images, orthogonal fast-scan directions, and
   vertical drift measurements. These are needed to constrain B and to
   distinguish global offset from intra-frame distortion.
4. A known real surface or feature map, to separate drift from morphology and
   to evaluate image metrics against an independently known reference.
5. Tests on protocols not used for fitting, repeated thermal cycles, and
   held-out validation. The slow protocol here is an untuned forward
   comparison, not an experimental validation.
6. Characterization of scanner creep/hysteresis, feedback bandwidth, tip
   geometry, and ambient stability if those effects are not negligible.
7. Uncertainty estimates and identifiability analysis for effective parameters
   before any predictive or control application.

## Limitations relevant to interpretation

The model is linearized and lumped: it neglects nonlinear thermo-mechanics,
finite-element spatial heat transfer, tip convolution, feedback dynamics,
piezo creep/hysteresis, vibration, and ambient fluctuations. It assumes a
constant ambient temperature and static sample morphology. It is a prototype
for structured forward simulation and future inverse modelling, not an
experimentally validated instrument replica. Numerical verification confirms
internal consistency (zero drift, conservation of the linear mapping, raster
ordering, out-of-bounds detection, step-size convergence, and shared
instrument settings), not physical validity.

## Meeting-ready takeaway

> A six-state effective thermal model with hidden frame and scanner states
> reproduces the key AFM drift phenomenology: constant-temperature holds still
> drift; lateral and vertical components have different images of error; and
> heating rate changes intra-scan distortion without changing the static
> surface. For the default parameters, slow heating sharply reduces geometric
> and localization error but leaves a larger residual Z contribution, so
> “slower is better” is not universally true. Calibration will require
> temperature measurements beyond the holder sensors plus independent
> tip–sample displacement and real-surface data.
