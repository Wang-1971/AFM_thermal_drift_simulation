"""Uncertainty propagation for the calibrated AFM thermal-drift model.

The components are kept separate:

* measurement uncertainty -- known sensor and drift noise standard deviations;
* parameter uncertainty -- local joint covariance and trajectory-level block
  bootstrap;
* initial-state uncertainty -- random initial thermal excursions;
* model-form uncertainty -- spread across alternative calibrated model
  structures, reported as a diagnostic rather than a probability interval.

The primary parameter ensemble is a local Gaussian approximation around the
joint estimate.  It is labelled as such; it is not an exact Bayesian posterior
and arbitrary parameter envelopes are not presented as calibrated confidence
intervals.  Empirical coverage is evaluated on independent synthetic noise
replicates of held-out observations where available.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import expm

from .coupling_identification import (
    CouplingIdentificationConfig,
    _assemble_design_and_response,
    feature_trajectory_from_thermal,
)
from .drift_model import AXIS_NAMES, DriftModelConfig, compute_drift
from .evaluation import feature_localization_errors, image_error_metrics
from .observation_model import ObservationDataset, TemperatureObservation
from .phase2_evaluation import simulate_phase1_model
from .raster_scan import ScanConfig, simulate_raster_scan
from .reference_surface import ReferenceSurface
from .state_space import simulate_thermal_state_space
from .thermal_identification import (
    ThermalIdentificationConfig,
    identify_holder_time_constants,
)
from .thermal_model import ThermalConfig


@dataclass(frozen=True)
class UncertaintyConfig:
    """Ensemble sizes, confidence level, and bootstrap block settings."""

    n_parameter_realizations: int = 12
    n_initial_state_realizations: int = 6
    n_bootstrap: int = 8
    n_coverage_replicates: int = 100
    confidence_level: float = 0.95
    block_length_samples: int = 20
    random_seed: int = 202602
    initial_state_std_C: tuple[float, float, float, float, float, float] = (
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
    )
    image_metrics_for_initial_state: bool = True

    def __post_init__(self) -> None:
        for name in (
            "n_parameter_realizations",
            "n_initial_state_realizations",
            "n_bootstrap",
            "n_coverage_replicates",
            "block_length_samples",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError("confidence_level must lie strictly inside (0, 1)")
        if len(self.initial_state_std_C) != 6 or any(v < 0.0 for v in self.initial_state_std_C):
            raise ValueError("initial_state_std_C must contain six non-negative values")

    @classmethod
    def lightweight(cls) -> "UncertaintyConfig":
        return cls(
            n_parameter_realizations=8,
            n_initial_state_realizations=4,
            n_bootstrap=4,
            n_coverage_replicates=50,
        )

    @classmethod
    def research(cls) -> "UncertaintyConfig":
        return cls(
            n_parameter_realizations=100,
            n_initial_state_realizations=40,
            n_bootstrap=40,
            n_coverage_replicates=500,
        )


@dataclass
class UncertaintyResult:
    """Parameter ensemble, intervals, image uncertainty, and coverage diagnostics."""

    forecast_protocol: str
    time_s: np.ndarray
    config: UncertaintyConfig
    parameter_samples: dict[str, np.ndarray]
    parameter_draws_clipped_fraction: float
    temperature_parameter_median_C: np.ndarray
    temperature_parameter_lower_C: np.ndarray
    temperature_parameter_upper_C: np.ndarray
    temperature_prediction_lower_C: np.ndarray
    temperature_prediction_upper_C: np.ndarray
    drift_parameter_median_nm: np.ndarray
    drift_parameter_lower_nm: np.ndarray
    drift_parameter_upper_nm: np.ndarray
    drift_prediction_lower_nm: np.ndarray
    drift_prediction_upper_nm: np.ndarray
    drift_samples_nm: np.ndarray
    temperature_samples_C: np.ndarray
    peak_lateral_nm: np.ndarray
    intra_scan_lateral_nm: np.ndarray
    image_rmse_vs_reference_nm: np.ndarray | None
    image_rmse_vs_ground_truth_nm: np.ndarray | None
    feature_localization_mean_error_nm: np.ndarray | None
    image_median_combined_nm: np.ndarray | None
    image_std_combined_nm: np.ndarray | None
    image_lower_combined_nm: np.ndarray | None
    image_upper_combined_nm: np.ndarray | None
    coverage: dict[str, Any]
    bootstrap: dict[str, Any]
    initial_state: dict[str, Any]
    model_form: dict[str, Any]
    measurement_uncertainty: dict[str, Any]
    runtime_s: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        result = {
            "forecast_protocol": self.forecast_protocol,
            "config": self.config.__dict__,
            "parameter_draws_clipped_fraction": self.parameter_draws_clipped_fraction,
            "peak_lateral_nm": self.peak_lateral_nm.tolist(),
            "intra_scan_lateral_nm": self.intra_scan_lateral_nm.tolist(),
            "image_rmse_vs_reference_nm": None
            if self.image_rmse_vs_reference_nm is None
            else self.image_rmse_vs_reference_nm.tolist(),
            "image_rmse_vs_ground_truth_nm": None
            if self.image_rmse_vs_ground_truth_nm is None
            else self.image_rmse_vs_ground_truth_nm.tolist(),
            "feature_localization_mean_error_nm": None
            if self.feature_localization_mean_error_nm is None
            else self.feature_localization_mean_error_nm.tolist(),
            "coverage": self.coverage,
            "bootstrap": self.bootstrap,
            "initial_state": self.initial_state,
            "model_form": self.model_form,
            "measurement_uncertainty": self.measurement_uncertainty,
            "runtime_s": self.runtime_s,
            "metadata": self.metadata,
        }
        if include_samples:
            result["parameter_samples"] = {
                key: value.tolist() for key, value in self.parameter_samples.items()
            }
            result["drift_samples_nm"] = self.drift_samples_nm.tolist()
            result["temperature_samples_C"] = self.temperature_samples_C.tolist()
        return result


# ---------------------------------------------------------------------------
# Block bootstrap utilities
# ---------------------------------------------------------------------------
def moving_block_indices(n_samples: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Resample a trajectory using a circular moving-block index sequence."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if block_length <= 0:
        raise ValueError("block_length must be positive")
    if n_samples <= 1:
        return np.arange(n_samples)
    length = min(int(block_length), n_samples)
    n_blocks = int(np.ceil(n_samples / length))
    starts = rng.integers(0, n_samples, size=n_blocks)
    indices = np.concatenate(
        [(start + np.arange(length)) % n_samples for start in starts]
    )
    return indices[:n_samples]


def resample_block_residuals(
    residuals: np.ndarray, block_length: int, rng: np.random.Generator
) -> np.ndarray:
    """Resample whole residual time blocks, sharing the same time blocks across columns."""
    array = np.asarray(residuals, dtype=float)
    if array.ndim != 2:
        raise ValueError("residuals must have shape (n_times, n_channels)")
    indices = moving_block_indices(array.shape[0], block_length, rng)
    return array[indices, :]


def _predict_temperatures_at_observation(
    program: Any,
    thermal_config: ThermalConfig,
    observation: TemperatureObservation,
) -> np.ndarray:
    from .observation_model import temperature_prediction

    return temperature_prediction(
        simulate_thermal_state_space(
            program,
            thermal_config,
            output_times_s=observation.time_s,
        ),
        observation.time_s,
        observation.sensor_indices,
        observation.bias_C,
    )


def bootstrap_thermal_parameters(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    fitted_thermal_config: ThermalConfig,
    *,
    config: UncertaintyConfig | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Trajectory-level residual block bootstrap for holder time constants.

    Whole residual blocks are resampled on the measurement grid, preserving
    temporal correlation.  This bootstrap conditions on the fitted hidden
    parameters and is not a full joint bootstrap.
    """
    cfg = config or UncertaintyConfig()
    generator = rng or np.random.default_rng(cfg.random_seed)
    temp_observations = [
        observation.temperature
        for observation in observations
        if observation.temperature is not None
    ]
    temp_names = [
        name
        for name, observation in zip(protocol_names, observations)
        if observation.temperature is not None
    ]
    samples: list[np.ndarray] = []
    success: list[bool] = []
    for _ in range(cfg.n_bootstrap):
        boot_observations: list[TemperatureObservation] = []
        for name, observation in zip(temp_names, temp_observations):
            prediction = _predict_temperatures_at_observation(
                programs[name], fitted_thermal_config, observation
            )
            residuals = observation.values_C - prediction
            # Missing entries are excluded from the residual pool and remain
            # missing in the synthetic bootstrap observation.
            finite_rows = np.all(np.isfinite(residuals), axis=1) | np.any(
                np.isfinite(residuals), axis=1
            )
            cleaned = np.where(np.isfinite(residuals), residuals, 0.0)
            boot_residuals = resample_block_residuals(
                cleaned, cfg.block_length_samples, generator
            )
            boot_values = prediction + boot_residuals
            boot_values = np.where(observation.mask, boot_values, np.nan)
            boot_observations.append(
                TemperatureObservation(
                    time_s=observation.time_s.copy(),
                    sensor_indices=observation.sensor_indices,
                    values_C=boot_values,
                    sigma_C=observation.sigma_C.copy(),
                    mask=observation.mask.copy(),
                    bias_C=observation.bias_C.copy(),
                )
            )
        fit = identify_holder_time_constants(
            boot_observations,
            temp_names,
            programs,
            fitted_thermal_config,
            config=ThermalIdentificationConfig(
                start_factors=(1.0,),
                max_nfev=100,
                ftol=1.0e-8,
                xtol=1.0e-8,
                gtol=1.0e-8,
            ),
        )
        samples.append(fit.tau_hat_s.copy())
        success.append(bool(fit.success))
    array = np.asarray(samples, dtype=float)
    if array.size == 0:
        return {"n": 0, "samples": None, "success_rate": 0.0}
    return {
        "n": int(array.shape[0]),
        "samples": array,
        "success": success,
        "success_rate": float(np.mean(success)),
        "confidence_interval_95_s": [
            [float(np.percentile(array[:, i], 2.5)), float(np.percentile(array[:, i], 97.5))]
            for i in range(4)
        ],
        "note": (
            "Moving-block residual bootstrap on temperature trajectories; hidden "
            "parameters are held at the fitted values. This is separate from the "
            "local joint covariance ensemble."
        ),
    }


def bootstrap_coupling(
    observations: Sequence[ObservationDataset],
    protocol_names: Sequence[str],
    programs: Mapping[str, Any],
    fitted_thermal_config: ThermalConfig,
    fitted_coupling: np.ndarray,
    *,
    config: UncertaintyConfig | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Trajectory-level residual block bootstrap for the coupling matrix.

    The fitted thermal trajectory is held fixed.  Residual blocks from each
    protocol are resampled jointly across displacement axes, preserving the
    temporal correlation of the measurements.  Unobserved axes remain NaN.
    """
    cfg = config or UncertaintyConfig()
    generator = rng or np.random.default_rng(cfg.random_seed + 17)
    coupling = np.asarray(fitted_coupling, dtype=float)
    if coupling.shape != (3, 5):
        raise ValueError("fitted_coupling must have shape (3, 5)")
    samples: list[np.ndarray] = []
    for _ in range(cfg.n_bootstrap):
        designs: dict[str, np.ndarray] = {}
        response_parts: dict[str, list[np.ndarray]] = {axis: [] for axis in AXIS_NAMES}
        weight_parts: dict[str, list[np.ndarray]] = {axis: [] for axis in AXIS_NAMES}
        axis_blocks: dict[str, list[np.ndarray]] = {axis: [] for axis in AXIS_NAMES}
        for name, observation in zip(protocol_names, observations):
            drift = observation.drift
            if drift is None:
                continue
            grid = np.unique(
                np.concatenate(
                    [
                        np.asarray(programs[name].time_grid(), dtype=float),
                        np.asarray(drift.time_s, dtype=float),
                    ]
                )
            )
            thermal = simulate_thermal_state_space(
                programs[name], fitted_thermal_config, output_times_s=grid
            )
            features = feature_trajectory_from_thermal(thermal)
            assembled = _assemble_design_and_response(
                [drift],
                [name],
                {name: features},
                config=CouplingIdentificationConfig(method="wls"),
            )
            for axis in AXIS_NAMES:
                if not assembled["design_rows"][axis]:
                    continue
                axis_index = AXIS_NAMES.index(axis)
                design = np.vstack(assembled["design_rows"][axis])
                response = np.concatenate(assembled["response_rows"][axis])
                weights = np.concatenate(assembled["weight_rows"][axis])
                residual = response - design @ coupling[axis_index, :5]
                boot_residual = resample_block_residuals(
                    residual.reshape(-1, 1), cfg.block_length_samples, generator
                ).reshape(-1)
                pseudo_response = design @ coupling[axis_index, :5] + boot_residual
                response_parts[axis].append(pseudo_response)
                weight_parts[axis].append(weights)
                axis_blocks[axis].append(design)
        boot_coupling = np.full((3, 5), np.nan, dtype=float)
        for axis in AXIS_NAMES:
            if not axis_blocks[axis]:
                continue
            design = np.vstack(axis_blocks[axis])
            response = np.concatenate(response_parts[axis])
            weights = np.concatenate(weight_parts[axis])
            weighted_design = design * weights[:, None]
            weighted_response = response * weights
            boot_coupling[AXIS_NAMES.index(axis), :] = np.linalg.lstsq(
                weighted_design, weighted_response, rcond=None
            )[0]
        samples.append(boot_coupling)
    array = np.asarray(samples, dtype=float)
    if array.size == 0:
        return {"n": 0, "samples": None}
    intervals = {}
    for axis_index, axis in enumerate(AXIS_NAMES):
        intervals[axis] = []
        for feature_index in range(5):
            column = array[:, axis_index, feature_index]
            finite = column[np.isfinite(column)]
            if finite.size:
                intervals[axis].append(
                    [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]
                )
            else:
                intervals[axis].append(None)
    return {
        "n": int(array.shape[0]),
        "samples": array,
        "confidence_interval_95_nm_per_K_by_axis": intervals,
        "note": (
            "Moving-block residual bootstrap of drift trajectories conditional on "
            "the fitted thermal model. This quantifies conditional coupling "
            "uncertainty, not the full joint posterior."
        ),
    }


# ---------------------------------------------------------------------------
# Parameter and initial-state sampling
# ---------------------------------------------------------------------------
def _parameter_bounds(parameterization: Any) -> tuple[np.ndarray, np.ndarray]:
    lower: list[float] = []
    upper: list[float] = []
    for kind, target in zip(parameterization.kinds, parameterization.targets):
        if kind.startswith("log_tau"):
            if kind == "log_tau_holder":
                base = float(parameterization.base_thermal_config.tau_holder_s[int(target)])
            elif kind == "log_tau_frame":
                base = float(parameterization.base_thermal_config.tau_frame_s)
            else:
                base = float(parameterization.base_thermal_config.tau_scanner_s)
            lower.append(float(np.log(base * 0.1)))
            upper.append(float(np.log(base * 10.0)))
        elif kind.startswith("logit_"):
            lower.append(-6.0)
            upper.append(6.0)
        elif kind == "coupling":
            lower.append(-20.0)
            upper.append(20.0)
        elif kind == "sensor_bias":
            lower.append(-50.0)
            upper.append(50.0)
        else:
            raise ValueError(f"Unsupported parameter kind: {kind}")
    return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)


def sample_parameter_draws(
    parameterization: Any,
    covariance_u: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Draw local Gaussian parameter vectors and clip to admissible bounds."""
    covariance = np.asarray(covariance_u, dtype=float)
    n = parameterization.n_parameters
    if covariance.shape != (n, n):
        raise ValueError("covariance_u must match the parameterization dimension")
    if n_draws <= 0:
        return np.empty((0, n), dtype=float), 0.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues < -1.0e-8 * max(1.0, float(np.max(np.abs(eigenvalues))))):
        raise ValueError("covariance_u is not positive semidefinite; refusing to sample")
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    root = eigenvectors * np.sqrt(eigenvalues)[None, :]
    standard = rng.standard_normal((n_draws, n))
    draws = parameterization.u_nominal[None, :] + standard @ root.T
    lower, upper = _parameter_bounds(parameterization)
    clipped = np.clip(draws, lower[None, :], upper[None, :])
    fraction = float(np.mean(np.any(np.abs(clipped - draws) > 1.0e-12, axis=1)))
    return clipped, fraction


def _quantiles(
    samples: np.ndarray, lower_percentile: float, upper_percentile: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    array = np.asarray(samples, dtype=float)
    return (
        np.percentile(array, 50.0, axis=0),
        np.percentile(array, lower_percentile, axis=0),
        np.percentile(array, upper_percentile, axis=0),
    )


def _simulate_draw(
    program: Any,
    thermal_config: ThermalConfig,
    coupling: np.ndarray,
    scan_config: ScanConfig,
    surface: ReferenceSurface,
    *,
    x0: np.ndarray | None = None,
    ground_truth_image_nm: np.ndarray | None = None,
    compute_images: bool = True,
) -> dict[str, Any]:
    times = np.asarray(program.time_grid(), dtype=float)
    thermal = simulate_thermal_state_space(
        program, thermal_config, output_times_s=times, x0=x0
    )
    drift = compute_drift(
        thermal,
        DriftModelConfig(tuple(tuple(float(v) for v in row) for row in np.asarray(coupling, dtype=float))),
    )
    result: dict[str, Any] = {
        "time_s": times,
        "temperature_C": thermal.temperatures_C.copy(),
        "drift_nm": drift.displacement_nm.copy(),
        "peak_lateral_nm": float(np.max(drift.lateral_magnitude_nm)),
        "image_metrics": None,
        "image": None,
        "intra_scan_lateral_nm": None,
        "image_rmse_vs_reference_nm": None,
        "image_rmse_vs_ground_truth_nm": None,
        "feature_localization_mean_error_nm": None,
    }
    if not compute_images:
        return result
    scan = simulate_raster_scan(drift, surface, scan_config, program)
    result["image"] = scan.image_xyz_nm.copy()
    result["intra_scan_lateral_nm"] = float(
        np.max(np.hypot(scan.drift_nm[..., 0], scan.drift_nm[..., 1]))
    )
    data_range = float(np.max(scan.reference_height_nm) - np.min(scan.reference_height_nm))
    image_metrics = {
        "vs_reference_surface": image_error_metrics(
            scan.reference_height_nm,
            scan.image_xyz_nm,
            valid_mask=scan.valid_mask,
            ssim_data_range_nm=data_range,
        )
    }
    result["image_rmse_vs_reference_nm"] = image_metrics["vs_reference_surface"]["rmse_nm"]
    if ground_truth_image_nm is not None:
        image_metrics["vs_ground_truth_distorted"] = image_error_metrics(
            ground_truth_image_nm,
            scan.image_xyz_nm,
            valid_mask=scan.valid_mask,
            ssim_data_range_nm=data_range,
        )
        result["image_rmse_vs_ground_truth_nm"] = image_metrics[
            "vs_ground_truth_distorted"
        ]["rmse_nm"]
    result["image_metrics"] = image_metrics
    feature_metrics = feature_localization_errors(
        scan.reference_height_nm,
        scan.image_xyz_nm,
        surface,
        scan,
        image_key="combined_xyz",
    )
    result["feature_localization_mean_error_nm"] = feature_metrics["mean_error_nm"]
    result["feature_localization_metrics"] = feature_metrics
    return result


def _intervals_from_samples(
    samples: np.ndarray, confidence: float
) -> dict[str, np.ndarray]:
    lower = 50.0 * (1.0 - confidence)
    upper = 50.0 * (1.0 + confidence)
    median, low, high = _quantiles(samples, lower, upper)
    return {
        "median": median,
        "lower": low,
        "upper": high,
        "lower_percentile": lower,
        "upper_percentile": upper,
    }


def _collect_image_stack(results: Sequence[Mapping[str, Any]]) -> np.ndarray | None:
    images = [result["image"] for result in results if result.get("image") is not None]
    if not images:
        return None
    return np.asarray(images, dtype=float)


# ---------------------------------------------------------------------------
# Main uncertainty analysis
# ---------------------------------------------------------------------------
def run_uncertainty_analysis(
    *,
    parameterization: Any,
    covariance_u: np.ndarray | None,
    fitted_thermal_config: ThermalConfig,
    fitted_coupling_nm_per_K: np.ndarray,
    calibration_observations: Sequence[ObservationDataset],
    calibration_protocols: Sequence[str],
    programs: Mapping[str, Any],
    forecast_protocol_name: str,
    surface: ReferenceSurface,
    scan_config: ScanConfig,
    truth_run: Any | None = None,
    ground_truth_image_nm: np.ndarray | None = None,
    measurement_sigma_C: float = 0.035,
    measurement_sigma_nm: Sequence[float] = (0.75, 0.75, 0.20),
    model_form_predictions: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    config: UncertaintyConfig | None = None,
) -> UncertaintyResult:
    """Run parameter, initial-state, measurement, and model-form uncertainty analyses."""
    cfg = config or UncertaintyConfig()
    import time

    start = time.perf_counter()
    program = programs[forecast_protocol_name]
    times = np.asarray(program.time_grid(), dtype=float)
    rng = np.random.default_rng(cfg.random_seed)
    confidence = cfg.confidence_level
    lower_pct = 50.0 * (1.0 - confidence)
    upper_pct = 50.0 * (1.0 + confidence)

    # -------------------- Parameter ensemble --------------------
    if covariance_u is None:
        raise ValueError(
            "A full-rank covariance is required for the primary parameter ensemble. "
            "The singular FIM must not be inverted to obtain one."
        )
    u_draws, clipped_fraction = sample_parameter_draws(
        parameterization, covariance_u, cfg.n_parameter_realizations, rng
    )
    thermal_draws: list[ThermalConfig] = []
    coupling_draws = []
    for u in u_draws:
        thermal, coupling, _biases = parameterization.physical(u)
        thermal_draws.append(thermal)
        coupling_draws.append(coupling)
    parameter_results = [
        _simulate_draw(
            program,
            thermal,
            coupling,
            scan_config,
            surface,
            ground_truth_image_nm=ground_truth_image_nm,
            compute_images=True,
        )
        for thermal, coupling in zip(thermal_draws, coupling_draws)
    ]
    temp_samples = np.stack([result["temperature_C"] for result in parameter_results], axis=0)
    drift_samples = np.stack([result["drift_nm"] for result in parameter_results], axis=0)
    drift_quantiles = _intervals_from_samples(drift_samples, confidence)
    temp_quantiles = _intervals_from_samples(temp_samples, confidence)
    # Prediction intervals add measurement noise to sensor rows/axes.
    drift_noise_sigma = np.asarray(measurement_sigma_nm, dtype=float)
    temp_prediction_samples = temp_samples.copy()
    temp_prediction_samples[:, :, :4] += rng.normal(
        0.0, float(measurement_sigma_C), size=temp_samples[:, :, :4].shape
    )
    drift_prediction_samples = drift_samples + rng.normal(
        0.0, drift_noise_sigma, size=drift_samples.shape
    )
    drift_prediction = _intervals_from_samples(drift_prediction_samples, confidence)
    temp_prediction = _intervals_from_samples(temp_prediction_samples, confidence)

    peak_lateral = np.array([result["peak_lateral_nm"] for result in parameter_results])
    intra_scan = np.array(
        [
            result["intra_scan_lateral_nm"]
            if result["intra_scan_lateral_nm"] is not None
            else np.nan
            for result in parameter_results
        ]
    )
    image_rmse_ref = np.array(
        [
            result["image_rmse_vs_reference_nm"]
            if result["image_rmse_vs_reference_nm"] is not None
            else np.nan
            for result in parameter_results
        ]
    )
    image_rmse_gt = np.array(
        [
            result["image_rmse_vs_ground_truth_nm"]
            if result["image_rmse_vs_ground_truth_nm"] is not None
            else np.nan
            for result in parameter_results
        ]
    )
    feature_errors = np.array(
        [
            result["feature_localization_mean_error_nm"]
            if result["feature_localization_mean_error_nm"] is not None
            else np.nan
            for result in parameter_results
        ]
    )
    image_stack = _collect_image_stack(parameter_results)
    image_median = image_std = image_lower = image_upper = None
    if image_stack is not None:
        combined = image_stack
        median_image, low_image, high_image = _quantiles(
            combined, lower_pct, upper_pct
        )
        image_median = median_image
        image_std = np.std(combined, axis=0, ddof=1) if combined.shape[0] > 1 else np.zeros_like(median_image)
        image_lower = low_image
        image_upper = high_image

    # -------------------- Initial-state uncertainty --------------------
    initial_state_summary: dict[str, Any] = {
        "n": 0,
        "note": "initial-state component disabled or no realizations requested",
    }
    if cfg.n_initial_state_realizations > 0:
        initial_rng = np.random.default_rng(cfg.random_seed + 101)
        std = np.asarray(cfg.initial_state_std_C, dtype=float)
        initial_results: list[dict[str, Any]] = []
        x0_draws: list[np.ndarray] = []
        for _ in range(cfg.n_initial_state_realizations):
            x0 = initial_rng.normal(0.0, std)
            x0_draws.append(x0)
            initial_results.append(
                _simulate_draw(
                    program,
                    fitted_thermal_config,
                    fitted_coupling_nm_per_K,
                    scan_config,
                    surface,
                    x0=x0,
                    ground_truth_image_nm=ground_truth_image_nm,
                    compute_images=cfg.image_metrics_for_initial_state,
                )
            )
        initial_temp_samples = np.stack(
            [result["temperature_C"] for result in initial_results], axis=0
        )
        initial_drift_samples = np.stack(
            [result["drift_nm"] for result in initial_results], axis=0
        )
        initial_temp_q = _intervals_from_samples(initial_temp_samples, confidence)
        initial_drift_q = _intervals_from_samples(initial_drift_samples, confidence)
        initial_state_summary = {
            "n": cfg.n_initial_state_realizations,
            "initial_state_std_C": std.tolist(),
            "x0_samples_C": np.asarray(x0_draws).tolist(),
            "temperature_median_C": initial_temp_q["median"].tolist(),
            "temperature_lower_C": initial_temp_q["lower"].tolist(),
            "temperature_upper_C": initial_temp_q["upper"].tolist(),
            "drift_median_nm": initial_drift_q["median"].tolist(),
            "drift_lower_nm": initial_drift_q["lower"].tolist(),
            "drift_upper_nm": initial_drift_q["upper"].tolist(),
            "peak_lateral_quantiles_nm": {
                "median": float(np.median([result["peak_lateral_nm"] for result in initial_results])),
                "lower": float(np.percentile([result["peak_lateral_nm"] for result in initial_results], lower_pct)),
                "upper": float(np.percentile([result["peak_lateral_nm"] for result in initial_results], upper_pct)),
            },
            "note": (
                "Random initial thermal excursions at the nominal fitted parameters; "
                "this isolates initial-state uncertainty from parameter uncertainty."
            ),
        }

    # -------------------- Bootstrap parameter uncertainty --------------------
    bootstrap: dict[str, Any] = {}
    if cfg.n_bootstrap > 0:
        bootstrap_rng = np.random.default_rng(cfg.random_seed + 202)
        thermal_boot = bootstrap_thermal_parameters(
            calibration_observations,
            calibration_protocols,
            programs,
            fitted_thermal_config,
            config=cfg,
            rng=bootstrap_rng,
        )
        coupling_boot = bootstrap_coupling(
            calibration_observations,
            calibration_protocols,
            programs,
            fitted_thermal_config,
            fitted_coupling_nm_per_K,
            config=cfg,
            rng=np.random.default_rng(cfg.random_seed + 303),
        )
        bootstrap = {
            "thermal_holder": {
                key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in thermal_boot.items()
            },
            "coupling": {
                key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in coupling_boot.items()
            },
            "note": (
                "Trajectory-level moving-block residual bootstrap. Thermal holder and "
                "conditional coupling bootstrap are separate; they preserve temporal "
                "correlation and are reported alongside, not instead of, the local "
                "joint covariance ensemble."
            ),
        }

    # -------------------- Coverage diagnostics --------------------
    coverage: dict[str, Any] = {
        "available": False,
        "note": "No independent truth run was supplied.",
    }
    if truth_run is not None:
        truth_times = np.asarray(truth_run.time_s, dtype=float)
        if truth_times.shape != times.shape or not np.allclose(truth_times, times):
            coverage = {
                "available": False,
                "note": "Truth run timestamps do not match the forecast grid; coverage skipped.",
            }
        else:
            true_drift = np.asarray(truth_run.drift_nm, dtype=float)
            true_temp = np.asarray(truth_run.sensor_true_C, dtype=float)
            param_drift_intervals = _intervals_from_samples(drift_samples, confidence)
            param_temp_intervals = _intervals_from_samples(temp_samples[:, :, :4], confidence)
            coverage = {
                "available": True,
                "parameter_interval_drift_fraction_within": {
                    AXIS_NAMES[i]: float(
                        np.mean(
                            (true_drift[:, i] >= param_drift_intervals["lower"][:, i])
                            & (true_drift[:, i] <= param_drift_intervals["upper"][:, i])
                        )
                    )
                    for i in range(3)
                },
                "parameter_interval_holder_temperature_fraction_within": [
                    float(
                        np.mean(
                            (true_temp[:, i] >= param_temp_intervals["lower"][:, i])
                            & (true_temp[:, i] <= param_temp_intervals["upper"][:, i])
                        )
                    )
                    for i in range(4)
                ],
                "prediction_interval_drift_fraction_within_new_observations": {},
                "new_observation_replicates": cfg.n_coverage_replicates,
                "note": (
                    "Coverage is empirical for the supplied synthetic/independent run. "
                    "For new observations, independent Gaussian noise is added to the "
                    "fixed synthetic truth; this diagnoses predictive-interval calibration "
                    "conditional on the fitted model."
                ),
            }
            rng_cov = np.random.default_rng(cfg.random_seed + 404)
            for i, axis in enumerate(AXIS_NAMES):
                inside = []
                for _ in range(cfg.n_coverage_replicates):
                    noisy = true_drift[:, i] + rng_cov.normal(
                        0.0, drift_noise_sigma[i], size=true_drift[:, i].size
                    )
                    inside.append(
                        np.mean(
                            (noisy >= drift_prediction["lower"][:, i])
                            & (noisy <= drift_prediction["upper"][:, i])
                        )
                    )
                coverage["prediction_interval_drift_fraction_within_new_observations"][axis] = float(
                    np.mean(inside)
                )
            temp_inside = []
            for _ in range(cfg.n_coverage_replicates):
                noisy = true_temp + rng_cov.normal(
                    0.0, float(measurement_sigma_C), size=true_temp.shape
                )
                temp_inside.append(
                    np.mean(
                        (noisy >= temp_prediction["lower"][:, :4])
                        & (noisy <= temp_prediction["upper"][:, :4])
                    )
                )
            coverage["prediction_interval_holder_temperature_fraction_within_new_observations"] = float(
                np.mean(temp_inside)
            )

    # -------------------- Model-form diagnostic spread --------------------
    model_form: dict[str, Any] = {
        "available": False,
        "note": "No alternative model predictions were supplied.",
    }
    if model_form_predictions:
        arrays = []
        names = list(model_form_predictions)
        for name in names:
            model_times, model_drift = model_form_predictions[name]
            if model_times.shape != times.shape or not np.allclose(model_times, times):
                raise ValueError("Model-form predictions must share the forecast time grid")
            arrays.append(np.asarray(model_drift, dtype=float))
        stack = np.stack(arrays, axis=0)
        spread = np.std(stack, axis=0, ddof=1) if stack.shape[0] > 1 else np.zeros_like(stack[0])
        model_form = {
            "available": True,
            "models": names,
            "drift_std_nm": spread.tolist(),
            "drift_range_nm": (np.max(stack, axis=0) - np.min(stack, axis=0)).tolist(),
            "note": (
                "Diagnostic model-structure spread across alternative calibrated "
                "models, not a probability distribution or a calibrated confidence interval."
            ),
        }

    # -------------------- Parameter sample metadata --------------------
    parameter_samples = {
        "u": u_draws,
        "tau_holder_s": np.array([thermal.tau_holder_s for thermal in thermal_draws]),
        "tau_frame_s": np.array([thermal.tau_frame_s for thermal in thermal_draws]),
        "tau_scanner_s": np.array([thermal.tau_scanner_s for thermal in thermal_draws]),
        "coupling_nm_per_K": np.asarray(coupling_draws),
    }
    runtime = time.perf_counter() - start
    drifts_q = drift_quantiles
    temps_q = temp_quantiles
    return UncertaintyResult(
        forecast_protocol=forecast_protocol_name,
        time_s=times,
        config=cfg,
        parameter_samples=parameter_samples,
        parameter_draws_clipped_fraction=clipped_fraction,
        temperature_parameter_median_C=temps_q["median"],
        temperature_parameter_lower_C=temps_q["lower"],
        temperature_parameter_upper_C=temps_q["upper"],
        temperature_prediction_lower_C=temp_prediction["lower"],
        temperature_prediction_upper_C=temp_prediction["upper"],
        drift_parameter_median_nm=drifts_q["median"],
        drift_parameter_lower_nm=drifts_q["lower"],
        drift_parameter_upper_nm=drifts_q["upper"],
        drift_prediction_lower_nm=drift_prediction["lower"],
        drift_prediction_upper_nm=drift_prediction["upper"],
        drift_samples_nm=drift_samples,
        temperature_samples_C=temp_samples,
        peak_lateral_nm=peak_lateral,
        intra_scan_lateral_nm=intra_scan,
        image_rmse_vs_reference_nm=image_rmse_ref,
        image_rmse_vs_ground_truth_nm=image_rmse_gt,
        feature_localization_mean_error_nm=feature_errors,
        image_median_combined_nm=image_median,
        image_std_combined_nm=image_std,
        image_lower_combined_nm=image_lower,
        image_upper_combined_nm=image_upper,
        coverage=coverage,
        bootstrap=bootstrap,
        initial_state=initial_state_summary,
        model_form=model_form,
        measurement_uncertainty={
            "temperature_std_C": float(measurement_sigma_C),
            "drift_std_nm": drift_noise_sigma.tolist(),
            "note": (
                "Known/assumed i.i.d. Gaussian noise used for synthetic observations; "
                "it is one component of the prediction intervals."
            ),
        },
        runtime_s=runtime,
        metadata={
            "primary_ensemble": (
                "local Gaussian approximation from the joint Fisher information at the "
                "calibrated identifiable parameterization"
            ),
            "confidence_interval_label": (
                "approximate parameter-induced intervals under the local Gaussian "
                "approximation; they are not exact Bayesian credible intervals"
            ),
            "coverage_note": (
                "Coverage diagnostics are conditional on the fitted model and the "
                "synthetic truth; they do not replace independent experimental validation."
            ),
            "images": (
                "predicted images are model-based predictions, not corrected/restored images"
            ),
        },
    )


__all__ = [
    "UncertaintyConfig",
    "UncertaintyResult",
    "moving_block_indices",
    "resample_block_residuals",
    "bootstrap_thermal_parameters",
    "bootstrap_coupling",
    "sample_parameter_draws",
    "run_uncertainty_analysis",
]
