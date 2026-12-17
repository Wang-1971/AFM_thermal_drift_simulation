# Numerical Verification Summary

**Scope of verification.** These tests establish internal numerical and
software consistency of the Phase 1 forward model. They do **not** establish
experimental validity or calibrate the model to a real AFM.

## Command and result

```bash
python -m pytest -q --junitxml=results/verification/pytest_junit.xml
```

Result: **60 passed, 0 failed, 0 skipped** (8.91 s) on the recorded test
environment.

- Console log: `results/verification/pytest_results.txt`
- Machine-readable JUnit report: `results/verification/pytest_junit.xml`
- Python 3.14.0; NumPy 2.5.5; SciPy 1.18.1; Matplotlib 3.11.2; pandas 3.1.2;
  PyYAML 6.0.5; pytest 9.2.0.

Test-file breakdown:

| Test file | Tests |
|---|---:|
| `test_temperature_program.py` | 15 |
| `test_thermal_model.py` | 10 |
| `test_raster_scan.py` | 9 |
| `test_drift_model.py` | 8 |
| `test_configuration.py` | 7 |
| `test_virtual_sensors.py` | 6 |
| `test_evaluation.py` | 5 |
| **Total** | **60** |

## Required conditions

| # | Condition | Verifying test(s) |
|---:|---|---|
| 1 | Constant ambient temperature produces zero thermal drift | `test_constant_ambient_temperature_produces_zero_drift` |
| 2 | Zero coupling produces zero displacement | `test_zero_coupling_produces_zero_displacement_even_for_warm_holders` |
| 3 | Equal initial/final stage temperatures permit recovery toward equilibrium | `test_states_recover_toward_ambient_after_long_recovery` |
| 4 | Thermal states remain numerically stable | `test_six_state_solution_has_expected_structure`, `test_thermal_states_remain_bounded_and_stable` |
| 5 | Noise-free sensors match true states | `test_noise_free_unbiased_enabled_sensors_match_true_states` |
| 6 | Fixed seed reproduces sensor noise | `test_fixed_random_seed_reproduces_noisy_sensor_measurements` |
| 7 | Zero drift reproduces the reference image | `test_zero_drift_reproduces_reference_image` |
| 8 | Pure Z drift adds height only | `test_pure_z_drift_adds_height_without_changing_sampling_coordinates` |
| 9 | Pure XY drift changes coordinates without independent Z offset | `test_pure_xy_drift_changes_coordinates_without_independent_z_offset` |
| 10 | Constant lateral offset gives expected translation | `test_known_constant_lateral_displacement_gives_expected_translation` |
| 11 | Acquisition timestamps increase with scan order | `test_raster_timestamps_increase_in_scan_order_and_include_retrace_dead_time` |
| 12 | Out-of-domain interpolation is detected | `test_out_of_bounds_sampling_is_detected_not_clipped_or_wrapped`, `test_reference_surface_interpolation_outside_domain_is_nan` |
| 13 | Reducing ODE step size does not materially change results | `test_ode_step_reduction_does_not_materially_change_results` |
| 14 | Both protocols use identical instrument parameters | `test_protocols_use_identical_instrument_parameters`, `test_comparison_pipeline_shares_one_instrument_and_one_surface` |

Additional checks cover:

- thermal-hold relaxation (a constant stage temperature is not equilibrium);
- sensor biases, disabled sensors, sampling-rate gaps, and independent random
  streams;
- sensor noise not entering the forward physics;
- analytic drift velocity versus central finite differences;
- mode contributions summing to total displacement;
- temperature-program continuity, stage boundaries, arbitrary-rate
  construction, and invalid-parameter rejection;
- scan retrace accounting and optional bidirectional acquisition;
- image error, SSIM behavior, and invalid-mask reporting;
- configuration parsing, snapshots, and invalid-section rejection.

## Interpretation

A pass means the code is self-consistent and the required numerical properties
hold for the tested configurations. It does not mean that the six effective
thermal states, the uncalibrated coupling matrix, or the synthetic reference
surface describe a particular physical AFM. Experimental identification and
validation remain Phase 2 work.
