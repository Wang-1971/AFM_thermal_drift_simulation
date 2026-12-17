# Phase 2 Parameter Identification Report

**Scope.** Local structural and practical identifiability analysis of the
Phase 1 six-state thermal model, its sensor biases, and effective
thermo-mechanical coupling. All results are local diagnostics on synthetic
data, not global proof and not experimental validation.

## Model and parameterization

State: `x = [delta T_holder1..4, delta T_frame, delta T_scanner]`.
Input: `u = T_stage - T_ambient`.
Outputs: four holder temperatures, XYZ drift, and optional axes.

The full structural parameter vector contains all six thermal time constants,
two hidden thermal gains, 15 coupling coefficients, and four sensor biases.
The practical identifiable parameterization fixes hidden gains at nominal and
estimates four holder time constants, two hidden time constants, and 15 coupling
coefficients (hidden gains excluded by the exact scaling symmetry below).

## Structural findings

1. **Holder time constants** are structurally identifiable from their own
   temperature sensors.
2. **Sensor biases** are structurally identifiable from absolute temperature
   traces under known stage input and ambient initialization.
3. **Hidden time constants and gains** do not affect holder temperature outputs.
   Temperature-only rank is 8/12: four holder time constants plus four biases;
   the four hidden thermal parameters have zero sensitivity.
4. **Gain–coupling scaling symmetry.** For a hidden state driven linearly from
   ambient, `g_k -> c g_k` and `B[:,k] -> B[:,k]/c` leaves displacement
   unchanged. Numerically the frame and scanner symmetry checks changed drift
   by at most `2.3e-13 nm` and `1.4e-13 nm`. Therefore hidden gains and
   coupling columns are not separately identifiable from drift when gains are
   free.
5. **Hidden-mode label symmetry.** Both hidden states are driven by the same
   holder mean. Exchanging their time constants, gains, and coupling columns
   changed drift by at most `2.5e-13 nm`. Without independent frame/scanner
   temperature measurements, the labels "frame" and "scanner" are not anchored.
6. The full joint structural rank is **25/27**; the two missing directions are
   the two gain–coupling scaling symmetries. The hidden-mode label symmetry is
   discrete and is not visible as a local rank deficiency.

## Practical findings

The practical Fisher information at the M3 estimate is full rank (21/21) with
condition number about `5.3e4`. The classification for the tested multi-protocol
calibration set is:

- **Identifiable under tested conditions:** all four holder time constants, both
  hidden time constants, all holder-mean and north–south coupling coefficients,
  all frame and scanner coupling coefficients, and several remaining entries.
- **Weakly identifiable:** `B_x,east_west_difference`,
  `B_x,north_south_difference`, `B_y,east_west_difference`, and
  `B_z,east_west_difference` (marginal relative standard error above 25 %).
- **Exact structural confounds:** hidden gains versus their coupling columns;
  hidden frame/scanner label exchange.
- **Not identifiable from holder temperatures alone:** hidden time constants and
  gains.

The east–west feature direction is highly correlated with other thermal
features and has a very small retained singular value. Parameter correlations,
the full sensitivity matrix, and local confidence intervals are stored in
`results/phase2/identifiability/`.

## Recommended treatment

| Quantity | Treatment |
|---|---|
| Four holder time constants | Estimate from holder temperatures with positive, bounded nonlinear least squares. |
| Four sensor biases | Independently calibrate or estimate as affine nuisance parameters; known zero in the synthetic benchmark. |
| Hidden frame/scanner gains | Fix at documented nominal values unless independent measurements exist. |
| Hidden frame/scanner time constants | Fix for parsimony, or estimate with drift only when local information and profile likelihoods support it; report wide uncertainty. |
| Frame/scanner coupling columns | Report as effective products conditional on fixed gains. |
| East–west coupling coefficients | Estimate but mark weakly identifiable; use dedicated multi-rate excitation and regularization sensitivity checks. |
| Unobserved drift axes | Do not report those rows as identified; leave them NaN. |
| Hidden-mode labels | Require independent frame/scanner temperature measurements to anchor. |

## Consequences

- A low drift fitting error does not establish accurate individual coupling
  coefficients or hidden thermal states.
- Sensor-subset tests show that effective coupling can partly compensate for
  large unobserved holder time-constant errors on a held-out drift trajectory.
- Adding drift observations can produce a full-rank linear observability matrix,
  but it does not remove the gain–coupling degeneracy or poor practical
  conditioning.
- The reciprocal-network observability result is a property of an unvalidated
  structural hypothesis, not evidence for the real instrument.

Detailed machine-readable results are in
`results/phase2/identifiability/structural_report.json`,
`results/phase2/identifiability/practical_identifiability.json`,
`results/phase2/identifiability/profile_likelihoods.json`, and the associated
`.npz` and `.csv` files.
