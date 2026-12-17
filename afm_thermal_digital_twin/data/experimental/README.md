# Experimental HS-AFM trajectory data interface

This directory is for real experimental inputs. No measured data are supplied
in this repository, and no synthetic values in this repository are presented
as measurements.

## Files

- `trajectory_template.csv` — the recommended wide CSV schema (header only).
- `metadata_template.yaml` — optional run metadata such as ambient temperature,
  frame rate, pixel size, scan direction, and the declared drift-reference time.

## Recommended CSV columns

Required for a useful calibration run:

| Column | Meaning | Unit |
|---|---|---|
| `experiment_id` | unique run identifier | — |
| `time_s` | monotonic sample time | s |
| `stage_temperature_C` | stage set-point or measured stage temperature | °C |
| `sensor_1_C` … `sensor_4_C` | holder temperature sensors (some may be missing) | °C |
| `drift_x_nm`, `drift_y_nm`, `drift_z_nm` | relative tip–sample displacement | nm |

Optional columns:

- `frame_index`, `frame_start_time_s`, `frame_end_time_s`
- `frame_rate_Hz`, `pixel_size_nm`, `scan_direction`
- `drift_uncertainty_x_nm`, `drift_uncertainty_y_nm`, `drift_uncertainty_z_nm`
- `temperature_uncertainty_C`
- `ambient_temperature_C`
- `drift_reference_time_s`

Missing sensor columns or NaN values are allowed and preserved as missingness.
An X/Y-only trajectory is supported; the Z coupling coefficients are then left
as NaN and are not reported as identified.

## Units and signs

Set the units and sign convention explicitly in code via
`ExperimentalDataConfig` and `SignConvention`. The default assumption is
sampling-coordinate displacement. If the values came from image registration of
an apparent feature shift, declare `source="image_registration"`; the default
mapping is `sampling = (-1, -1, +1) * image_registration` for `(x, y, z)` and
can be changed in the configuration. The interface verifies the convention
using a known synthetic translation in the test suite.

No low-frequency detrending, smoothing, or automatic drift removal is applied
at ingestion. Those operations can remove the thermal signal Phase 2 aims to
identify. Reference alignment is performed only when explicitly requested.

## Three data-availability modes

- **Mode A — synthetic calibration:** complete here; uses the Phase 1 digital
  twin and documented alternative instruments.
- **Mode B — experimental calibration:** interface implemented. Real
  synchronized temperature and HS-AFM drift trajectories must be supplied.
- **Mode C — drift-only experimental analysis:** descriptive trajectory
  statistics and qualitative comparison with simulations are implemented. It
  does not uniquely identify thermal parameters and no such claim is made.

## Frame-level observations

A frame-level image-registration drift is a temporal average (and possibly a
feature-shift estimate), not necessarily an instantaneous displacement. Set
`observation_mode: frame_averaged` and provide `frame_start_time_s` and
`frame_end_time_s`; the coupling observation operator then uses the
frame-averaged thermal features. No frame-level observation is silently treated
as instantaneous.
