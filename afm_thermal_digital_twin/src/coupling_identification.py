"""Thermo-mechanical coupling identification from drift observations.

The linear displacement model is ``d(t) = B theta(t)`` where ``theta`` contains
the five thermal features of the Phase 1 model.  For reference-aligned
measurements the module uses

    delta_d(t) = B [theta(t) - theta(t_ref)]

rather than fitting absolute thermal features to an offset-removed drift
trajectory.  Only displacement axes present in the measurements are estimated;
unobserved rows of B are returned as NaN and are never reported as identified.

Estimation methods: ordinary least squares, weighted least squares, ridge
regularization on standardized weighted columns, and constrained least squares
via ``scipy.optimize.lsq_linear``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear

from .drift_model import thermal_features as phase1_thermal_features
from .observation_model import DriftObservation, frame_average_timeseries
from .thermal_model import ThermalResult

FEATURE_NAMES: tuple[str, ...] = (
    "holder_mean",
    "east_west_difference",
    "north_south_difference",
    "frame",
    "scanner",
)
AXES: tuple[str, ...] = ("x", "y", "z")


@dataclass
class FeatureTrajectory:
    """Five-feature thermal trajectory on its own time grid."""

    time_s: np.ndarray
    theta: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.theta = np.asarray(self.theta, dtype=float)
        if self.time_s.ndim != 1 or self.time_s.size == 0:
            raise ValueError("time_s must be a non-empty 1D array")
        if self.theta.ndim != 2 or self.theta.shape[0] != self.time_s.size:
            raise ValueError("theta must have shape (n_times, n_features)")
        if self.theta.shape[1] != len(self.feature_names):
            raise ValueError("feature_names must match the number of columns of theta")
        if np.any(np.diff(self.time_s) <= 0.0):
            raise ValueError("time_s must be strictly increasing")


def feature_trajectory_from_thermal(result: ThermalResult) -> FeatureTrajectory:
    theta, _ = phase1_thermal_features(result)
    return FeatureTrajectory(time_s=result.time_s.copy(), theta=theta)


@dataclass(frozen=True)
class CouplingIdentificationConfig:
    """Fitting method, regularization, bounds, and reference policy."""

    method: str = "wls"
    ridge_alpha: float = 0.0
    bounds_nm_per_K: tuple[float, float] = (-100.0, 100.0)
    fit_intercept: bool = False
    reference_time_s: float | None = None
    rank_tolerance: float | None = None
    covariance_mode: str = "residual_scaled"

    def __post_init__(self) -> None:
        if self.method not in {"ols", "wls", "ridge", "constrained"}:
            raise ValueError("method must be 'ols', 'wls', 'ridge', or 'constrained'")
        if self.method == "ridge" and self.ridge_alpha <= 0.0:
            raise ValueError("ridge method requires a positive ridge_alpha")
        if self.ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be non-negative")
        low, high = self.bounds_nm_per_K
        if low >= high:
            raise ValueError("bounds_nm_per_K must satisfy low < high")
        if self.covariance_mode not in {"known_noise", "residual_scaled"}:
            raise ValueError("covariance_mode must be 'known_noise' or 'residual_scaled'")


@dataclass
class CouplingEstimate:
    """Estimated coupling matrix plus fit and identifiability diagnostics."""

    coupling_nm_per_K: np.ndarray
    coupling_std_nm_per_K: np.ndarray | None
    intercept_nm: np.ndarray
    estimated_axes: tuple[str, ...]
    unobserved_axes: tuple[str, ...]
    feature_names: tuple[str, ...]
    method: str
    ridge_alpha: float
    reference_times_s: dict[str, float]
    rank_by_axis: dict[str, int]
    singular_values_by_axis: dict[str, list[float]]
    condition_number_by_axis: dict[str, float | None]
    feature_rank_by_axis: dict[str, int]
    feature_singular_values_by_axis: dict[str, list[float]]
    feature_condition_number_by_axis: dict[str, float | None]
    feature_correlation_by_axis: dict[str, list[list[float]]]
    n_rows_by_axis: dict[str, int]
    rmse_nm_by_axis: dict[str, float | None]
    mae_nm_by_axis: dict[str, float | None]
    rss_by_axis: dict[str, float | None]
    reduced_chi2_by_axis: dict[str, float | None]
    covariance_by_axis: dict[str, list[list[float]] | None]
    design_by_axis: dict[str, np.ndarray]
    response_by_axis: dict[str, np.ndarray]
    weights_by_axis: dict[str, np.ndarray]
    feature_matrix_by_axis: dict[str, np.ndarray]
    runtime_s: float
    success: bool
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "coupling_nm_per_K": self.coupling_nm_per_K.tolist(),
            "coupling_std_nm_per_K": None
            if self.coupling_std_nm_per_K is None
            else self.coupling_std_nm_per_K.tolist(),
            "intercept_nm": self.intercept_nm.tolist(),
            "estimated_axes": list(self.estimated_axes),
            "unobserved_axes": list(self.unobserved_axes),
            "feature_names": list(self.feature_names),
            "method": self.method,
            "ridge_alpha": self.ridge_alpha,
            "reference_times_s": self.reference_times_s,
            "rank_by_axis": self.rank_by_axis,
            "singular_values_by_axis": self.singular_values_by_axis,
            "condition_number_by_axis": self.condition_number_by_axis,
            "feature_rank_by_axis": self.feature_rank_by_axis,
            "feature_singular_values_by_axis": self.feature_singular_values_by_axis,
            "feature_condition_number_by_axis": self.feature_condition_number_by_axis,
            "feature_correlation_by_axis": self.feature_correlation_by_axis,
            "n_rows_by_axis": self.n_rows_by_axis,
            "rmse_nm_by_axis": self.rmse_nm_by_axis,
            "mae_nm_by_axis": self.mae_nm_by_axis,
            "rss_by_axis": self.rss_by_axis,
            "reduced_chi2_by_axis": self.reduced_chi2_by_axis,
            "covariance_by_axis": self.covariance_by_axis,
            "runtime_s": self.runtime_s,
            "success": self.success,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }


def _rank_and_spectrum(
    matrix: np.ndarray, tolerance: float | None = None
) -> tuple[int, np.ndarray, float | None]:
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular.size == 0:
        return 0, singular, None
    tol = (
        tolerance
        if tolerance is not None
        else np.finfo(float).eps * max(matrix.shape) * singular[0]
    )
    rank = int(np.sum(singular > tol))
    condition = float(singular[0] / singular[-1]) if singular[-1] > tol else None
    return rank, singular, condition


def _feature_correlation(features: np.ndarray) -> list[list[float]]:
    if features.shape[0] < 2 or features.shape[1] < 2:
        return []
    covariance = features.T @ features
    scale = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    outer = np.outer(scale, scale)
    corr = np.divide(
        covariance, outer, out=np.full_like(covariance, np.nan), where=outer > 0.0
    )
    return corr.tolist()


def _interpolate_theta(
    feature: FeatureTrajectory, times: np.ndarray
) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    if times.size == 0:
        return np.empty((0, feature.theta.shape[1]), dtype=float)
    tolerance = 1.0e-9 * max(1.0, float(feature.time_s[-1]))
    if times[0] < feature.time_s[0] - tolerance or times[-1] > feature.time_s[-1] + tolerance:
        raise ValueError("Observation times lie outside the supplied thermal feature trajectory")
    output = np.empty((times.size, feature.theta.shape[1]), dtype=float)
    for column in range(feature.theta.shape[1]):
        output[:, column] = PchipInterpolator(feature.time_s, feature.theta[:, column])(
            np.clip(times, feature.time_s[0], feature.time_s[-1])
        )
    return output


def _frame_averaged_theta(
    feature: FeatureTrajectory,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    if starts.shape != ends.shape or starts.ndim != 1:
        raise ValueError("Frame start/end arrays must be matching 1D arrays")
    if starts.size == 0:
        return np.empty((0, feature.theta.shape[1]), dtype=float)
    tolerance = 1.0e-9 * max(1.0, float(feature.time_s[-1]))
    if starts[0] < feature.time_s[0] - tolerance or ends[-1] > feature.time_s[-1] + tolerance:
        raise ValueError("Frame intervals lie outside the supplied feature trajectory")
    extras: list[np.ndarray] = []
    for start, end in zip(starts, ends):
        extras.append(np.linspace(start, end, 21))
    dense = np.unique(
        np.concatenate(
            [
                feature.time_s[
                    (feature.time_s >= starts[0]) & (feature.time_s <= ends[-1])
                ],
                starts,
                ends,
                *extras,
            ]
        )
    )
    dense = dense[(dense >= feature.time_s[0]) & (dense <= feature.time_s[-1])]
    theta_dense = _interpolate_theta(feature, dense)
    return frame_average_timeseries(dense, theta_dense, starts, ends)


def _observation_reference(
    observation: DriftObservation, config: CouplingIdentificationConfig
) -> tuple[float, bool]:
    """Return (reference time, whether observed values should be offset-subtracted).

    If the observation declares a reference time, its values are treated as
    already reference-aligned (the recommended schema).  Otherwise the first
    observation time is used and both sides are explicitly referenced to it.
    """
    if observation.reference_time_s is not None:
        return float(observation.reference_time_s), False
    if config.reference_time_s is not None:
        return float(config.reference_time_s), True
    return float(observation.time_s[0]), True


def _observed_values_at_reference(
    observation: DriftObservation, axis: str, reference_time_s: float
) -> float | None:
    if axis not in observation.axes:
        return None
    local = observation.axes.index(axis)
    times = observation.time_s
    values = observation.values_nm[:, local]
    finite = np.isfinite(values)
    if not np.any(finite):
        return None
    if reference_time_s < times[finite][0] - 1.0e-9 or reference_time_s > times[finite][-1] + 1.0e-9:
        raise ValueError("Reference time lies outside the observed drift support")
    if np.count_nonzero(finite) == 1:
        return float(values[finite][0])
    return float(
        PchipInterpolator(times[finite], values[finite])(reference_time_s)
    )


def _assemble_design_and_response(
    observations: Sequence[DriftObservation],
    protocol_names: Sequence[str],
    feature_trajectories: Mapping[str, FeatureTrajectory],
    *,
    config: CouplingIdentificationConfig,
) -> dict[str, Any]:
    if len(observations) != len(protocol_names):
        raise ValueError("observations and protocol_names must have equal length")
    design_rows: dict[str, list[np.ndarray]] = {axis: [] for axis in AXES}
    response_rows: dict[str, list[np.ndarray]] = {axis: [] for axis in AXES}
    weight_rows: dict[str, list[np.ndarray]] = {axis: [] for axis in AXES}
    references: dict[str, float] = {}
    for protocol_name, observation in zip(protocol_names, observations):
        if protocol_name not in feature_trajectories:
            raise ValueError(f"Missing thermal feature trajectory for {protocol_name!r}")
        feature = feature_trajectories[protocol_name]
        reference_time, subtract_observed = _observation_reference(observation, config)
        if observation.mode == "frame_averaged" and subtract_observed:
            # For absolute frame-averaged data, use the first frame average as
            # the reference.  This choice is recorded in the output metadata.
            reference_time = float(observation.time_s[0])
        references[protocol_name] = reference_time
        theta_ref = _interpolate_theta(feature, np.array([reference_time]))[0]
        if observation.mode == "frame_averaged":
            if observation.frame_start_time_s is None or observation.frame_end_time_s is None:
                raise ValueError("Frame-averaged observation lacks frame intervals")
            theta_raw = _frame_averaged_theta(
                feature, observation.frame_start_time_s, observation.frame_end_time_s
            )
            # The observation times are frame centres; this is the time
            # coordinate associated with a frame-level measurement.
            design = theta_raw - theta_ref[None, :]
            observed = observation.values_nm.copy()
            sigma = observation.sigma_nm.copy()
            mask = observation.mask.copy()
            if subtract_observed:
                observed = observed - observed[0:1, :]
        else:
            theta_raw = _interpolate_theta(feature, observation.time_s)
            design = theta_raw - theta_ref[None, :]
            observed = observation.values_nm.copy()
            sigma = observation.sigma_nm.copy()
            mask = observation.mask.copy()
            if subtract_observed:
                for local, axis in enumerate(observation.axes):
                    offset = _observed_values_at_reference(observation, axis, reference_time)
                    if offset is not None:
                        observed[:, local] = observed[:, local] - offset
        for local, axis in enumerate(observation.axes):
            if axis not in design_rows:
                continue
            valid = mask[:, local] & np.isfinite(observed[:, local]) & np.isfinite(sigma[:, local])
            if not np.any(valid):
                continue
            design_rows[axis].append(design[valid, :])
            response_rows[axis].append(observed[valid, local])
            weight_rows[axis].append(1.0 / np.maximum(sigma[valid, local], 1.0e-12))
    return {
        "design_rows": design_rows,
        "response_rows": response_rows,
        "weight_rows": weight_rows,
        "references": references,
    }


def estimate_coupling(
    observations: Sequence[DriftObservation],
    protocol_names: Sequence[str],
    feature_trajectories: Mapping[str, FeatureTrajectory],
    *,
    config: CouplingIdentificationConfig | None = None,
) -> CouplingEstimate:
    """Estimate the rows of ``B`` for the drift axes present in observations.

    The function never invents rows for unobserved axes.  If the thermal
    design matrix is rank deficient, no covariance matrix is returned, because
    inverting a singular normal matrix would produce misleadingly finite
    standard errors.
    """
    cfg = config or CouplingIdentificationConfig()
    if len(observations) == 0:
        raise ValueError("At least one drift observation is required")
    import time

    start = time.perf_counter()
    assembled = _assemble_design_and_response(
        observations, protocol_names, feature_trajectories, config=cfg
    )
    design_rows = assembled["design_rows"]
    response_rows = assembled["response_rows"]
    weight_rows = assembled["weight_rows"]
    coupling = np.full((3, 5), np.nan, dtype=float)
    coupling_std = np.full((3, 5), np.nan, dtype=float)
    intercept = np.full(3, np.nan, dtype=float)
    estimated_axes: list[str] = []
    unobserved_axes: list[str] = []
    diagnostics: dict[str, Any] = {
        "rank_by_axis": {},
        "singular_values_by_axis": {},
        "condition_number_by_axis": {},
        "feature_rank_by_axis": {},
        "feature_singular_values_by_axis": {},
        "feature_condition_number_by_axis": {},
        "feature_correlation_by_axis": {},
        "n_rows_by_axis": {},
        "rmse_nm_by_axis": {},
        "mae_nm_by_axis": {},
        "rss_by_axis": {},
        "reduced_chi2_by_axis": {},
        "covariance_by_axis": {},
        "design_by_axis": {},
        "response_by_axis": {},
        "weights_by_axis": {},
        "feature_matrix_by_axis": {},
    }
    warnings: list[str] = []
    success = True
    covariance_present: bool = False
    for axis_idx, axis in enumerate(AXES):
        if not design_rows[axis]:
            unobserved_axes.append(axis)
            for key in (
                "rank_by_axis", "singular_values_by_axis", "condition_number_by_axis",
                "feature_rank_by_axis", "feature_singular_values_by_axis",
                "feature_condition_number_by_axis", "feature_correlation_by_axis",
                "n_rows_by_axis", "rmse_nm_by_axis", "mae_nm_by_axis", "rss_by_axis",
                "reduced_chi2_by_axis", "covariance_by_axis", "design_by_axis",
                "response_by_axis", "weights_by_axis", "feature_matrix_by_axis",
            ):
                diagnostics[key][axis] = None if key != "feature_correlation_by_axis" else []
            warnings.append(
                f"Axis {axis!r} is not observed; its B row is left NaN and is not identified."
            )
            continue
        estimated_axes.append(axis)
        x = np.vstack(design_rows[axis])
        y = np.concatenate(response_rows[axis])
        weights = np.concatenate(weight_rows[axis])
        feature_rank, feature_singular, feature_condition = _rank_and_spectrum(
            x, cfg.rank_tolerance
        )
        if cfg.fit_intercept:
            design = np.column_stack([x, np.ones(x.shape[0], dtype=float)])
        else:
            design = x
        design_rank, singular, condition = _rank_and_spectrum(
            design, cfg.rank_tolerance
        )
        diagnostics["rank_by_axis"][axis] = design_rank
        diagnostics["singular_values_by_axis"][axis] = singular.tolist()
        diagnostics["condition_number_by_axis"][axis] = condition
        diagnostics["feature_rank_by_axis"][axis] = feature_rank
        diagnostics["feature_singular_values_by_axis"][axis] = feature_singular.tolist()
        diagnostics["feature_condition_number_by_axis"][axis] = feature_condition
        diagnostics["feature_correlation_by_axis"][axis] = _feature_correlation(x)
        diagnostics["n_rows_by_axis"][axis] = int(y.size)
        diagnostics["design_by_axis"][axis] = design.copy()
        diagnostics["response_by_axis"][axis] = y.copy()
        diagnostics["weights_by_axis"][axis] = weights.copy()
        diagnostics["feature_matrix_by_axis"][axis] = x.copy()

        if cfg.method == "ols":
            effective_weights = np.ones_like(weights) if not cfg.fit_intercept else np.ones_like(weights)
            draw_weights = np.ones_like(weights)
        elif cfg.method in {"wls", "ridge", "constrained"}:
            effective_weights = weights
        else:
            raise ValueError(f"Unsupported method: {cfg.method}")
        if cfg.method == "ols":
            # OLS must not use measurement weights even if supplied.
            effective_weights = np.ones_like(weights)
        design_weighted = design * effective_weights[:, None]
        response_weighted = y * effective_weights
        # Standardize weighted design columns for ridge; record scales.
        column_scale = np.sqrt(np.sum(design_weighted**2, axis=0))
        column_scale = np.where(column_scale > 1.0e-15, column_scale, 1.0)
        design_scaled = design_weighted / column_scale[None, :]
        if cfg.method == "ridge":
            gram = design_scaled.T @ design_scaled + cfg.ridge_alpha * np.eye(design.shape[1])
            coefficients_scaled = np.linalg.solve(gram, design_scaled.T @ response_weighted)
            coefficients = coefficients_scaled / column_scale
            coefficients = np.atleast_1d(coefficients)
        elif cfg.method == "constrained":
            low, high = cfg.bounds_nm_per_K
            if cfg.fit_intercept:
                lower = np.concatenate([np.full(x.shape[1], low), [-1.0e6]])
                upper = np.concatenate([np.full(x.shape[1], high), [1.0e6]])
            else:
                lower = np.full(design.shape[1], low)
                upper = np.full(design.shape[1], high)
            solution = lsq_linear(
                design_weighted,
                response_weighted,
                bounds=(lower, upper),
                method="trf",
                max_iter=200,
            )
            if not solution.success:
                success = False
                warnings.append(f"Constrained fit for {axis!r} did not converge: {solution.message}")
            coefficients = np.asarray(solution.x, dtype=float)
        else:
            coefficients_scaled = np.linalg.lstsq(
                design_scaled, response_weighted, rcond=None
            )[0]
            coefficients = coefficients_scaled / column_scale
        coefficients = np.atleast_1d(coefficients)
        beta = coefficients[:5]
        coupling[axis_idx, :] = beta
        intercept[axis_idx] = float(coefficients[5]) if cfg.fit_intercept else 0.0
        predicted = design @ coefficients
        residual = y - predicted
        rss = float(np.dot(residual * effective_weights, residual * effective_weights))
        rmse = float(np.sqrt(np.mean(residual**2))) if residual.size else None
        mae = float(np.mean(np.abs(residual))) if residual.size else None
        dof = int(y.size - design.shape[1])
        reduced_chi2 = float(rss / dof) if dof > 0 else None
        diagnostics["rmse_nm_by_axis"][axis] = rmse
        diagnostics["mae_nm_by_axis"][axis] = mae
        diagnostics["rss_by_axis"][axis] = rss
        diagnostics["reduced_chi2_by_axis"][axis] = reduced_chi2

        # Covariance is defined only for full-rank designs.  For constrained
        # fits no standard covariance is reported when a bound is active.
        active_bound = False
        if cfg.method == "constrained":
            low, high = cfg.bounds_nm_per_K
            active_bound = bool(
                np.any(np.isclose(coefficients[:5], low))
                or np.any(np.isclose(coefficients[:5], high))
            )
        can_cov = design_rank == design.shape[1] and dof > 0 and not active_bound
        if can_cov:
            covariance_scaled = np.linalg.inv(
                design_scaled.T @ design_scaled
                + (cfg.ridge_alpha if cfg.method == "ridge" else 0.0)
                * np.eye(design.shape[1])
            )
            covariance = (
                covariance_scaled
                / column_scale[:, None]
                / column_scale[None, :]
            )
            if cfg.covariance_mode == "residual_scaled":
                covariance = covariance * max(reduced_chi2 if reduced_chi2 is not None else 1.0, 1.0)
            covariance_present = True
            diagnostics["covariance_by_axis"][axis] = covariance.tolist()
            standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
            coupling_std[axis_idx, :5] = standard_errors[:5]
        else:
            diagnostics["covariance_by_axis"][axis] = None
            if design_rank < design.shape[1]:
                warnings.append(
                    f"Rank-deficient design for {axis!r} (rank {design_rank} < {design.shape[1]}); "
                    "covariance and finite confidence intervals are withheld."
                )
            elif cfg.method == "constrained" and active_bound:
                warnings.append(
                    f"An active constraint on {axis!r} prevents a conventional covariance estimate."
                )
        if cfg.method == "ols":
            # Record that residual variance was used for uncertainty.
            pass

    runtime = time.perf_counter() - start
    if not estimated_axes:
        success = False
        warnings.append("No drift axis had enough finite observations for estimation.")
    return CouplingEstimate(
        coupling_nm_per_K=coupling,
        coupling_std_nm_per_K=coupling_std if covariance_present else None,
        intercept_nm=intercept,
        estimated_axes=tuple(estimated_axes),
        unobserved_axes=tuple(unobserved_axes),
        feature_names=FEATURE_NAMES,
        method=cfg.method,
        ridge_alpha=cfg.ridge_alpha,
        reference_times_s=assembled["references"],
        runtime_s=runtime,
        success=success,
        warnings=warnings,
        metadata={
            "fit_intercept": cfg.fit_intercept,
            "ridge_standardization": "weighted columns scaled by weighted L2 norm",
            "covariance_mode": cfg.covariance_mode,
            "covariance_note": (
                "Covariances are local and are withheld for rank-deficient designs. "
                "Constrained-fit covariances are withheld when a bound is active."
            ),
            "relative_reference_policy": (
                "Observations that declare drift_reference_time_s are treated as already "
                "reference-aligned; otherwise both drift and thermal features are referenced "
                "to the first observation time."
            ),
            "unobserved_axis_note": (
                "Unobserved axes are NaN in B and must not be interpreted as zero coupling."
            ),
        },
        **diagnostics,
    )


def coupling_design_rank(
    feature_trajectories: Mapping[str, FeatureTrajectory],
) -> dict[str, Any]:
    """Rank and singular values of stacked thermal features without fitting drift."""
    stack = np.vstack([feature.theta for feature in feature_trajectories.values()])
    rank, singular, condition = _rank_and_spectrum(stack)
    return {
        "rank": rank,
        "singular_values": singular.tolist(),
        "condition_number": condition,
        "correlation": _feature_correlation(stack),
        "n_rows": int(stack.shape[0]),
    }


__all__ = [
    "FeatureTrajectory",
    "feature_trajectory_from_thermal",
    "CouplingIdentificationConfig",
    "CouplingEstimate",
    "estimate_coupling",
    "coupling_design_rank",
]
