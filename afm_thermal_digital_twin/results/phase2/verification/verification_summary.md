# Phase 2 Numerical Verification Summary

**Scope.** Verification of the extended software and of internal numerical
consistency. These tests do not establish experimental validity or calibrate the
model to a real AFM.

## Commands and results

```bash
python -m pytest -q --junitxml=results/phase2/verification/pytest_junit.xml
# 106 passed in 9.47 s
```

```bash
python -m pytest -q tests/test_configuration.py tests/test_drift_model.py \
  tests/test_evaluation.py tests/test_raster_scan.py \
  tests/test_temperature_program.py tests/test_thermal_model.py \
  tests/test_virtual_sensors.py
# 60 passed in 6.69 s
```

The original Phase 1 suite therefore still passes in full. The extended suite
contains 60 Phase 1 tests and 46 Phase 2 tests.

- Full-suite console log: `results/phase2/verification/pytest_phase2_full.txt`
- Full-suite JUnit report: `results/phase2/verification/pytest_junit.xml`
- Preserved Phase 1-only rerun:
  `results/phase2/verification/pytest_phase1_only_final.txt`

Recorded software environment: Python 3.14.0, NumPy 2.4.6, SciPy 1.18.1,
Matplotlib 3.11.2, pandas 3.1.2, PyYAML 6.0.4, pytest 9.2.0.

## Baseline reproduction

The Phase 2 audit reran the Phase 1 fast- and slow-heating protocols with the
same instrument, surface, and scan settings. Every reported scalar metric
matched the stored Phase 1 exports with maximum absolute difference **0.0** at
the recorded precision. See
`results/phase2/audit/phase1_baseline_audit.json`.

The formal state-space propagator agrees with the preserved Phase 1 ODE solver:

| Quantity | Maximum absolute difference |
|---|---:|
| Temperature (°C) | 8.048 × 10⁻⁸ |
| Thermal features (K) | 4.194 × 10⁻⁸ |
| Thermal rates (°C/s) | 2.300 × 10⁻⁹ |

## Phase 2 numerical checks covered by the tests

- state-space/ODE equivalence;
- noise-free recovery of identifiable holder time constants;
- coupling recovery under full-rank excitation;
- correct relative-drift reference offsets;
- X/Y-only observations leave the Z coupling row unobserved/NaN;
- missing temperature sensors leave their time constants unidentified;
- unit conversion, coordinate transformation, and sign-convention handling;
- alignment across different sampling frequencies with gap masking;
- duplicate-timestamp detection;
- reproducible synthetic noise with fixed seeds;
- rank-deficient thermal-feature detection and withheld covariance;
- exact gain–coupling scaling and hidden-mode label symmetries;
- hidden-state unobservability from holder sensors alone;
- analytical observability test systems;
- positive time constants and admissible bounds;
- consistent quantile/interval calculations;
- no random timestamp leakage across calibration/test protocols;
- no hidden synthetic truth passed to calibration;
- deterministic optimizer-failure handling;
- consistency of predicted trajectories and raster image generation;
- preservation of the Phase 1 implementation and reported results;
- no machine-learning or Kalman-filter dependencies.

## Interpretation

A pass means that the implementation is self-consistent and that the tested
mathematical and software properties hold. It does not make the thermal model a
validated replica of a real AFM. Experimental validation remains pending.
