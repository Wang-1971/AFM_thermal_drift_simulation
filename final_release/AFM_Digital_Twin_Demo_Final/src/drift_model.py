"""Thermo-mechanical XYZ drift model.

Physical motivation
-------------------
A simple linear thermo-mechanical picture is

    Delta L = alpha * L0 * Delta T.

The full instrument has several components at different temperatures and with
different effective expansions, so the relative tip-sample displacement is
modelled as a linear combination of reduced thermal features::

    d(t) = B theta(t)

with ``d = [dx, dy, dz]^T`` in nanometres and

    theta(t) = [
        T_mean - T_ambient,
        Delta T_EW,
        Delta T_NS,
        T_frame - T_ambient,
        T_scanner - T_ambient,
    ]^T.

Each entry of B has units nm/K and is an *effective, uncalibrated* coupling
coefficient.  The matrix includes both sample-holder and hidden frame/scanner
contributions; it is not a material expansion tensor.

Coordinate and sign conventions
-------------------------------
The sample-holder frame is right-handed:

* +X is east, i.e. the nominal fast-scan direction;
* +Y is north, i.e. the nominal slow-scan direction;
* +Z is the recorded apparent-height axis.

A positive lateral component of d is the displacement of the tip relative to
the sample along +X or +Y, and therefore the sampling position is
``x_actual = x_nominal + delta_dx`` and ``y_actual = y_nominal + delta_dy``.
Equivalently, a feature at a fixed sample location appears shifted by
``-delta_d`` in the image.

The Z row of B is defined in the same coordinate as the measurement channel:
a positive ``delta_dz`` is a positive apparent-height offset, so that
``h_observed = h_ref(x_actual, y_actual) + delta_dz``.  This is the convention
used throughout the forward model.  If a different mechanical Z convention is
adopted, let ``s = +1`` when a positive mechanical relative displacement
increases the recorded height and ``s = -1`` when it decreases it.  Then

    d_z_apparent = s * d_z_mechanical,
    B_z_apparent = s * B_z_mechanical,

while the X and Y rows are unchanged.  In this implementation the Z coupling
row is already expressed in the apparent-height channel (s = +1 by
construction), and the absolute sign of physical expansion without calibration
should not be over-interpreted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
from scipy.interpolate import PchipInterpolator

from .thermal_model import ThermalResult


MODE_NAMES: tuple[str, ...] = (
    "holder_mean_perturbation",
    "east_west_difference",
    "north_south_difference",
    "frame_perturbation",
    "scanner_perturbation",
)
MODE_LABELS: tuple[str, ...] = (
    r"$T_{\mathrm{mean}}-T_{\mathrm{amb}}$",
    r"$\Delta T_{\mathrm{EW}}$",
    r"$\Delta T_{\mathrm{NS}}$",
    r"$T_{\mathrm{frame}}-T_{\mathrm{amb}}$",
    r"$T_{\mathrm{scanner}}-T_{\mathrm{amb}}$",
)
AXIS_NAMES: tuple[str, ...] = ("x", "y", "z")

DEFAULT_COUPLING_MATRIX_NM_PER_K: tuple[tuple[float, ...], ...] = (
    (9.00, 18.00, 2.00, -13.00, -4.00),
    (-5.00, -2.00, 14.00, 8.00, 3.00),
    (0.75, 0.08, 0.10, -0.45, -0.80),
)


@dataclass(frozen=True)
class DriftModelConfig:
    """Effective thermo-mechanical coupling matrix B (3x5, units nm/K)."""

    coupling_matrix_nm_per_K: tuple[tuple[float, ...], ...] = DEFAULT_COUPLING_MATRIX_NM_PER_K

    def __post_init__(self) -> None:
        matrix = tuple(tuple(float(v) for v in row) for row in self.coupling_matrix_nm_per_K)
        if len(matrix) != 3 or any(len(row) != 5 for row in matrix):
            raise ValueError("coupling_matrix_nm_per_K must have shape 3x5")
        if any(not np.isfinite(v) for row in matrix for v in row):
            raise ValueError("coupling_matrix_nm_per_K must contain only finite values")
        object.__setattr__(self, "coupling_matrix_nm_per_K", matrix)

    @property
    def matrix(self) -> np.ndarray:
        return np.asarray(self.coupling_matrix_nm_per_K, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {"coupling_matrix_nm_per_K": [list(row) for row in self.coupling_matrix_nm_per_K]}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "DriftModelConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown drift-config keys: {sorted(unknown)}")
        if "coupling_matrix_nm_per_K" not in values:
            raise ValueError("coupling_matrix_nm_per_K is required")
        return cls(
            coupling_matrix_nm_per_K=tuple(
                tuple(float(v) for v in row) for row in values["coupling_matrix_nm_per_K"]
            )
        )

    @classmethod
    def zero(cls) -> "DriftModelConfig":
        return cls(coupling_matrix_nm_per_K=tuple(tuple(0.0 for _ in range(5)) for _ in range(3)))


def thermal_features(thermal_result: ThermalResult) -> tuple[np.ndarray, np.ndarray]:
    """Return the five-feature vector theta and its time derivative.

    ``theta`` has shape ``(n_times, 5)`` and columns matching
    :data:`MODE_NAMES`.  The rates are analytic derivatives obtained from the
    thermal ODE right-hand side, not finite differences.
    """
    ambient = thermal_result.config.ambient_temperature_C
    theta = np.column_stack(
        [
            thermal_result.holder_mean_C - ambient,
            thermal_result.temperature_difference_EW_K,
            thermal_result.temperature_difference_NS_K,
            thermal_result.frame_temperature_C - ambient,
            thermal_result.scanner_temperature_C - ambient,
        ]
    )
    theta_rate = np.column_stack(
        [
            thermal_result.holder_mean_rate_C_per_s,
            thermal_result.temperature_difference_EW_rate_K_per_s,
            thermal_result.temperature_difference_NS_rate_K_per_s,
            thermal_result.rates_C_per_s[:, 4],
            thermal_result.rates_C_per_s[:, 5],
        ]
    )
    return theta, theta_rate


@dataclass
class DriftTrajectory:
    """Absolute XYZ drift and drift velocity on the thermal time grid.

    Attributes
    ----------
    displacement_nm:
        Absolute displacement relative to the initialized instrument state,
        shape ``(n, 3)``, columns x, y, z.
    velocity_nm_s:
        Instantaneous drift velocity, shape ``(n, 3)``.
    theta:
        Thermal feature vectors, shape ``(n, 5)``.
    mode_contributions_nm:
        Decomposition ``B_axis,mode * theta_mode`` with shape ``(n, 3, 5)``.
        Summing over the last axis reproduces ``displacement_nm``.
    """

    time_s: np.ndarray
    displacement_nm: np.ndarray
    velocity_nm_s: np.ndarray
    theta: np.ndarray
    mode_contributions_nm: np.ndarray
    config: DriftModelConfig

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.displacement_nm = np.asarray(self.displacement_nm, dtype=float)
        self.velocity_nm_s = np.asarray(self.velocity_nm_s, dtype=float)
        self.theta = np.asarray(self.theta, dtype=float)
        self.mode_contributions_nm = np.asarray(self.mode_contributions_nm, dtype=float)
        n = self.time_s.size
        if self.displacement_nm.shape != (n, 3):
            raise ValueError("displacement_nm must have shape (n, 3)")
        if self.velocity_nm_s.shape != (n, 3):
            raise ValueError("velocity_nm_s must have shape (n, 3)")
        if self.theta.shape != (n, 5):
            raise ValueError("theta must have shape (n, 5)")
        if self.mode_contributions_nm.shape != (n, 3, 5):
            raise ValueError("mode_contributions_nm must have shape (n, 3, 5)")

    @property
    def x_nm(self) -> np.ndarray:
        return self.displacement_nm[:, 0]

    @property
    def y_nm(self) -> np.ndarray:
        return self.displacement_nm[:, 1]

    @property
    def z_nm(self) -> np.ndarray:
        return self.displacement_nm[:, 2]

    @property
    def lateral_magnitude_nm(self) -> np.ndarray:
        return np.hypot(self.displacement_nm[:, 0], self.displacement_nm[:, 1])

    @property
    def speed_nm_s(self) -> np.ndarray:
        return np.linalg.norm(self.velocity_nm_s, axis=1)

    def as_dataframe(self):
        """Return a detailed drift table including mode contributions."""
        import pandas as pd

        data: dict[str, np.ndarray] = {"time_s": self.time_s}
        for idx, mode in enumerate(MODE_NAMES):
            data[f"theta_{mode}"] = self.theta[:, idx]
        for axis_idx, axis in enumerate(AXIS_NAMES):
            data[f"drift_{axis}_nm"] = self.displacement_nm[:, axis_idx]
            data[f"velocity_{axis}_nm_s"] = self.velocity_nm_s[:, axis_idx]
            for mode_idx, mode in enumerate(MODE_NAMES):
                data[f"contribution_{axis}_{mode}_nm"] = self.mode_contributions_nm[
                    :, axis_idx, mode_idx
                ]
        data["lateral_drift_magnitude_nm"] = self.lateral_magnitude_nm
        data["drift_speed_nm_s"] = self.speed_nm_s
        return pd.DataFrame(data)


def compute_drift(
    thermal_result: ThermalResult,
    config: DriftModelConfig,
) -> DriftTrajectory:
    """Map true thermal states to absolute XYZ tip-sample displacement and velocity."""
    theta, theta_rate = thermal_features(thermal_result)
    matrix = config.matrix
    contributions = theta[:, None, :] * matrix[None, :, :]
    displacement = contributions.sum(axis=2)
    velocity = theta_rate @ matrix.T
    return DriftTrajectory(
        time_s=thermal_result.time_s.copy(),
        displacement_nm=displacement,
        velocity_nm_s=velocity,
        theta=theta,
        mode_contributions_nm=contributions,
        config=config,
    )


def _validate_interp_times(trajectory: DriftTrajectory, times_s: np.ndarray) -> np.ndarray:
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times_s must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(times)):
        raise ValueError("times_s must contain only finite values")
    tolerance = 1.0e-9 * max(1.0, float(trajectory.time_s[-1]))
    if times[0] < -tolerance or times[-1] > trajectory.time_s[-1] + tolerance:
        raise ValueError("Requested times lie outside the drift trajectory")
    return np.clip(times, 0.0, trajectory.time_s[-1])


def drift_at_times(
    trajectory: DriftTrajectory, times_s: np.ndarray
) -> np.ndarray:
    """Interpolate absolute XYZ drift at arbitrary times (shape ``(n, 3)``)."""
    times = _validate_interp_times(trajectory, times_s)
    output = np.empty((times.size, 3), dtype=float)
    for axis in range(3):
        output[:, axis] = PchipInterpolator(
            trajectory.time_s, trajectory.displacement_nm[:, axis]
        )(times)
    return output


def velocity_at_times(
    trajectory: DriftTrajectory, times_s: np.ndarray
) -> np.ndarray:
    """Interpolate instantaneous XYZ drift velocity (shape ``(n, 3)``)."""
    times = _validate_interp_times(trajectory, times_s)
    output = np.empty((times.size, 3), dtype=float)
    for axis in range(3):
        output[:, axis] = PchipInterpolator(
            trajectory.time_s, trajectory.velocity_nm_s[:, axis]
        )(times)
    return output


def relative_drift(
    trajectory: DriftTrajectory,
    reference_time_s: float,
    times_s: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``d(t) - d(reference_time_s)`` in nanometres.

    If ``times_s`` is omitted the trajectory's own time grid is used.  This
    subtraction is the distinction between absolute thermal displacement and
    the intra-scan distortion that depends only on displacement accrued after
    the scan starts.
    """
    if times_s is None:
        times = trajectory.time_s.copy()
    else:
        times = np.asarray(times_s, dtype=float)
    absolute = drift_at_times(trajectory, times)
    reference = drift_at_times(
        trajectory, np.array([float(reference_time_s)], dtype=float)
    )[0]
    return absolute - reference


def drift_reversal_diagnostics(trajectory: DriftTrajectory) -> dict[str, Any]:
    """Locate sign reversals of drift velocity and report basic excursion statistics.

    A drift reversal is an extremum of displacement, equivalently a sign change
    of the analytically computed velocity.  The report distinguishes genuinely
    changing velocity from a global image translation, which has constant
    velocity and no intra-scan shape distortion.
    """
    time = trajectory.time_s
    velocity = trajectory.velocity_nm_s
    displacement = trajectory.displacement_nm
    result: dict[str, Any] = {
        "max_speed_nm_s": float(np.max(trajectory.speed_nm_s)),
        "time_of_max_speed_s": float(time[int(np.argmax(trajectory.speed_nm_s))]),
        "initial_speed_nm_s": float(trajectory.speed_nm_s[0]),
        "final_speed_nm_s": float(trajectory.speed_nm_s[-1]),
        "axes": {},
    }
    for axis_idx, axis in enumerate(AXIS_NAMES):
        d = displacement[:, axis_idx]
        v = velocity[:, axis_idx]
        max_idx = int(np.argmax(d))
        min_idx = int(np.argmin(d))
        zero_crossings: list[dict[str, Any]] = []
        max_abs_velocity = float(np.max(np.abs(v)))
        threshold = max(1.0e-12, 1.0e-9 * max_abs_velocity)
        for i in range(v.size - 1):
            if v[i] * v[i + 1] < 0.0 and abs(v[i]) > threshold and abs(v[i + 1]) > threshold:
                fraction = abs(v[i]) / (abs(v[i]) + abs(v[i + 1]))
                crossing_time = float(time[i] + fraction * (time[i + 1] - time[i]))
                crossing_displacement = float(
                    PchipInterpolator(time, d)(crossing_time)
                )
                zero_crossings.append(
                    {
                        "time_s": crossing_time,
                        "displacement_nm": crossing_displacement,
                        "from": "positive" if v[i] > 0 else "negative",
                        "to": "negative" if v[i] > 0 else "positive",
                    }
                )
        result["axes"][axis] = {
            "max_displacement_nm": float(d[max_idx]),
            "time_of_max_displacement_s": float(time[max_idx]),
            "min_displacement_nm": float(d[min_idx]),
            "time_of_min_displacement_s": float(time[min_idx]),
            "max_abs_velocity_nm_s": max_abs_velocity,
            "velocity_sign_reversals": zero_crossings,
            "number_of_velocity_sign_reversals": len(zero_crossings),
        }
    return result
