"""Scalar-only estimation, acceptance rules, and classical forecast baselines.

Phase 3A.2 keeps the supported scalar interaction-strength parameterization.
No hidden modes are fitted or deployed.  All methods receive the same causal
measurement history and temperature history; ground-truth strength profiles
are never part of an estimator input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

from .phase3_forecast import interpolate_theta, physical_increment
from .phase3a1_estimation import (
    A1Decomposition,
    A1LinearSystem,
    _subset_design,
    build_a1_linear_system_decomposition,
    extension_forecast_xy_decomposition,
    fit_method,
)
from .phase3a2_config import Phase3A2Config


@dataclass(frozen=True)
class AdaptationRule:
    name: str
    min_independent_contrasts: int
    max_conditional_se_a: float
    min_abs_a_update: float
    max_abs_a_deviation: float
    max_latest_release_age_s: float | None = None
    max_normalized_residual: float | None = None


@dataclass
class ScalarFitBase:
    prior_mean: float
    prior_std: float
    a_fit: float
    a_posterior_sd: float
    conditional_se_a: float
    conditional_information_a: float
    n_obs_per_axis: int
    n_independent_contrasts: int
    normalized_residual_rms: float
    condition_number: float
    diagnostics: dict[str, Any]


@dataclass
class ScalarAdaptationResult:
    rule_name: str
    prior_mean: float
    prior_std: float
    a_fit: float
    a_issued: float
    a_posterior_sd: float
    fallback: bool
    fallback_reason: str
    acceptance_reason: str
    conditional_se_a: float
    conditional_information_a: float
    n_obs_per_axis: int
    n_independent_contrasts: int
    effective_history_duration_s: float
    latest_effective_age_s: float
    latest_release_age_s: float
    normalized_residual_rms: float
    condition_number: float
    shared_reference_noise_std_nm: float
    diagnostics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_adaptation_rules(config: Phase3A2Config) -> dict[str, AdaptationRule]:
    rules: dict[str, AdaptationRule] = {}
    for item in config.candidate_rules:
        rules[str(item["name"])] = AdaptationRule(
            name=str(item["name"]),
            min_independent_contrasts=int(item["min_independent_contrasts"]),
            max_conditional_se_a=float(item["max_conditional_se_a"]),
            min_abs_a_update=float(item["min_abs_a_update"]),
            max_abs_a_deviation=float(item["max_abs_a_deviation"]),
            max_latest_release_age_s=(
                None
                if item.get("max_latest_release_age_s") is None
                else float(item["max_latest_release_age_s"])
            ),
            max_normalized_residual=(
                None
                if item.get("max_normalized_residual") is None
                else float(item["max_normalized_residual"])
            ),
        )
    return rules


def build_scalar_system(
    decomposition: A1Decomposition,
    *,
    theta_times: np.ndarray,
    theta: np.ndarray,
    history: Any,
    t0_s: float,
    mode_window_s: float = 120.0,
) -> A1LinearSystem:
    """Build the scalar-only system (hidden modes disabled)."""

    return build_a1_linear_system_decomposition(
        decomposition,
        theta_times,
        theta,
        history,
        decision_time_s=float(t0_s),
        mode_window_s=float(mode_window_s),
        include_modes=False,
        include_nuisance=True,
        name="phase3a2_scalar",
    )


def fit_scalar_prior(
    system: A1LinearSystem,
    *,
    prior_a_mean: float,
    prior_a_std: float,
) -> tuple[float, float, dict[str, Any]]:
    result, extra = fit_method(
        system,
        "scalar",
        prior_a_mean=float(prior_a_mean),
        prior_a_std=float(prior_a_std),
        prior_c_std=0.0,
    )
    return float(result.a_hat), float(result.a_posterior_sd), dict(extra)


def _residual_diagnostics(
    system: A1LinearSystem,
    extra: Mapping[str, Any],
) -> tuple[float, float]:
    if system.n_obs_per_axis == 0:
        return float("nan"), float("nan")
    x_w, y_w, names = _subset_design(system, "scalar")
    coef = np.asarray(extra.get("coef", []), dtype=float)
    if coef.shape[0] != x_w.shape[1]:
        return float("nan"), float("nan")
    residual = y_w - x_w @ coef
    rms = float(np.sqrt(np.mean(residual**2))) if residual.size else float("nan")
    condition = float(np.linalg.cond(x_w)) if x_w.size else float("inf")
    return rms, condition


def fit_scalar_base(
    system: A1LinearSystem,
    *,
    prior_a_mean: float,
    prior_a_std: float,
) -> ScalarFitBase:
    fit, extra = fit_method(
        system,
        "scalar",
        prior_a_mean=float(prior_a_mean),
        prior_a_std=float(prior_a_std),
        prior_c_std=0.0,
    )
    residual_rms, condition = _residual_diagnostics(system, extra)
    return ScalarFitBase(
        prior_mean=float(prior_a_mean),
        prior_std=float(prior_a_std),
        a_fit=float(fit.a_hat),
        a_posterior_sd=float(fit.a_posterior_sd),
        conditional_se_a=float(system.diagnostics["conditional_se_a"]),
        conditional_information_a=float(system.diagnostics["conditional_information_a"]),
        n_obs_per_axis=int(system.n_obs_per_axis),
        n_independent_contrasts=int(system.n_independent_contrasts),
        normalized_residual_rms=residual_rms,
        condition_number=condition,
        diagnostics=dict(system.diagnostics),
    )


def apply_adaptation_rule(
    base: ScalarFitBase,
    *,
    rule: AdaptationRule,
    measurement_summary: Mapping[str, Any],
) -> ScalarAdaptationResult:
    """Apply a causal acceptance rule to an already-fitted scalar coefficient."""

    latest_release_age = float(measurement_summary.get("latest_release_age_s", float("nan")))
    latest_effective_age = float(
        measurement_summary.get("latest_effective_age_s", float("nan"))
    )
    effective_history = float(
        measurement_summary.get("effective_history_duration_s", 0.0)
    )
    fallback = False
    fallback_reason = ""
    acceptance_reason = "accepted_scalar_only"
    if base.n_obs_per_axis == 0:
        fallback = True
        fallback_reason = "no_data"
        acceptance_reason = "fallback_no_data"
    elif base.n_independent_contrasts < int(rule.min_independent_contrasts):
        fallback = True
        fallback_reason = "insufficient_contrasts"
        acceptance_reason = "fallback_insufficient_contrasts"
    elif (
        (not np.isfinite(base.conditional_se_a))
        or base.conditional_se_a > float(rule.max_conditional_se_a)
    ):
        fallback = True
        fallback_reason = "insufficient_excitation"
        acceptance_reason = "fallback_insufficient_excitation"
    elif (
        rule.max_latest_release_age_s is not None
        and np.isfinite(latest_release_age)
        and latest_release_age > float(rule.max_latest_release_age_s)
    ):
        fallback = True
        fallback_reason = "observation_age"
        acceptance_reason = "fallback_observation_age"
    elif (
        rule.max_normalized_residual is not None
        and np.isfinite(base.normalized_residual_rms)
        and base.normalized_residual_rms > float(rule.max_normalized_residual)
    ):
        fallback = True
        fallback_reason = "residual_inconsistent"
        acceptance_reason = "fallback_residual_inconsistent"
    elif abs(base.a_fit - base.prior_mean) < float(rule.min_abs_a_update):
        fallback = True
        fallback_reason = "matched_deadband"
        acceptance_reason = "fallback_matched_deadband"
    elif abs(base.a_fit - base.prior_mean) > float(rule.max_abs_a_deviation):
        fallback = True
        fallback_reason = "instability_a"
        acceptance_reason = "fallback_instability_a"
    a_issued = float(base.prior_mean) if fallback else float(base.a_fit)
    return ScalarAdaptationResult(
        rule_name=rule.name,
        prior_mean=float(base.prior_mean),
        prior_std=float(base.prior_std),
        a_fit=float(base.a_fit),
        a_issued=a_issued,
        a_posterior_sd=float(base.a_posterior_sd),
        fallback=fallback,
        fallback_reason=fallback_reason,
        acceptance_reason=acceptance_reason,
        conditional_se_a=float(base.conditional_se_a),
        conditional_information_a=float(base.conditional_information_a),
        n_obs_per_axis=int(base.n_obs_per_axis),
        n_independent_contrasts=int(base.n_independent_contrasts),
        effective_history_duration_s=effective_history,
        latest_effective_age_s=latest_effective_age,
        latest_release_age_s=latest_release_age,
        normalized_residual_rms=float(base.normalized_residual_rms),
        condition_number=float(base.condition_number),
        shared_reference_noise_std_nm=float(
            measurement_summary.get("shared_reference_noise_std_nm", 0.0)
        ),
        diagnostics=dict(base.diagnostics),
    )


def fit_scalar_adaptive(
    system: A1LinearSystem,
    *,
    rule: AdaptationRule,
    prior_a_mean: float,
    prior_a_std: float,
    measurement_summary: Mapping[str, Any],
) -> ScalarAdaptationResult:
    """Fit the scalar coefficient and apply a causal acceptance rule."""

    base = fit_scalar_base(
        system,
        prior_a_mean=prior_a_mean,
        prior_a_std=prior_a_std,
    )
    return apply_adaptation_rule(
        base,
        rule=rule,
        measurement_summary=measurement_summary,
    )


def forecast_extension(
    decomposition: A1Decomposition,
    context: Mapping[str, Any],
    *,
    query_times_s: np.ndarray,
    t0_s: float,
    a: float,
    mode_window_s: float = 120.0,
) -> np.ndarray:
    theta_query = interpolate_theta(
        np.asarray(context["theta_t_grid"], dtype=float),
        np.asarray(context["result"].time_s, dtype=float),
        np.asarray(query_times_s, dtype=float),
    )
    return extension_forecast_xy_decomposition(
        decomposition,
        theta_query=theta_query,
        theta_t0=np.asarray(context["theta_t0"], dtype=float),
        query_times_s=np.asarray(query_times_s, dtype=float),
        decision_time_s=float(t0_s),
        a=float(a),
        c=np.zeros(2, dtype=float),
        mode_window_s=float(mode_window_s),
    )


def forecast_m3(
    service: Any,
    context: Mapping[str, Any],
    *,
    query_times_s: np.ndarray,
) -> np.ndarray:
    theta_query = interpolate_theta(
        np.asarray(context["theta_t_grid"], dtype=float),
        np.asarray(context["result"].time_s, dtype=float),
        np.asarray(query_times_s, dtype=float),
    )
    return physical_increment(
        service.models["M3"],
        np.asarray(context["theta_t0"], dtype=float),
        theta_query,
    )[:, :2]


def forecast_persistence(query_times_s: np.ndarray) -> np.ndarray:
    return np.zeros((len(np.asarray(query_times_s, dtype=float)), 2), dtype=float)


def forecast_constant_velocity(
    history: Any,
    *,
    query_times_s: np.ndarray,
    t0_s: float,
) -> np.ndarray:
    """Classical constant-velocity forecast from the same released history."""

    times = np.asarray(history.time_s, dtype=float)
    values = np.asarray(history.values_nm, dtype=float)
    if times.size < 2:
        return forecast_persistence(query_times_s)
    design = np.column_stack([np.ones(times.size), times - float(t0_s)])
    coef, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    velocity = coef[1, :]
    horizon = np.asarray(query_times_s, dtype=float) - float(t0_s)
    out = horizon[:, None] * velocity[None, :]
    out[np.abs(horizon) <= 1.0e-12] = 0.0
    return out


def forecast_strategy(
    service: Any,
    decomposition: A1Decomposition,
    context: Mapping[str, Any],
    measurement_history: Any,
    *,
    strategy: str,
    query_times_s: np.ndarray,
    t0_s: float,
    prior_a: float,
    f2_result: ScalarAdaptationResult | None,
    f3_result: ScalarAdaptationResult | None,
    mode_window_s: float = 120.0,
) -> np.ndarray:
    if strategy == "F0_nominal":
        return forecast_extension(
            decomposition,
            context,
            query_times_s=query_times_s,
            t0_s=t0_s,
            a=1.0,
            mode_window_s=mode_window_s,
        )
    if strategy == "F1_prior":
        return forecast_extension(
            decomposition,
            context,
            query_times_s=query_times_s,
            t0_s=t0_s,
            a=float(prior_a),
            mode_window_s=mode_window_s,
        )
    if strategy == "F2_online_nominal":
        if f2_result is None:
            raise ValueError("F2 requires a scalar adaptation result")
        return forecast_extension(
            decomposition,
            context,
            query_times_s=query_times_s,
            t0_s=t0_s,
            a=float(f2_result.a_issued),
            mode_window_s=mode_window_s,
        )
    if strategy == "F3_online_prior":
        if f3_result is None:
            raise ValueError("F3 requires a scalar adaptation result")
        return forecast_extension(
            decomposition,
            context,
            query_times_s=query_times_s,
            t0_s=t0_s,
            a=float(f3_result.a_issued),
            mode_window_s=mode_window_s,
        )
    if strategy == "M3_matched_base":
        # In the retained Phase 3A.1 nominal-base decomposition, a=0 is the
        # nested physical base of the I0 extension.  This is the matched
        # no-interaction control for the supported scalar parameterization.
        return forecast_extension(
            decomposition,
            context,
            query_times_s=query_times_s,
            t0_s=t0_s,
            a=0.0,
            mode_window_s=mode_window_s,
        )
    if strategy == "F4_persistence":
        return forecast_persistence(query_times_s)
    if strategy == "F4_constant_velocity":
        return forecast_constant_velocity(
            measurement_history.a1_history.history,
            query_times_s=query_times_s,
            t0_s=t0_s,
        )
    raise ValueError(f"Unsupported strategy {strategy!r}")
