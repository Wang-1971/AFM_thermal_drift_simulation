"""Causal prior-aware gating for the Phase 3A.3 scalar update.

The gate is an acceptance-rule ablation on the preserved F3 update.  It uses
only the released measurement history, the temperature-conditioned context,
the completed prior calibration, and the known measurement covariance.  It
never uses the true strength, a scenario label, a seed, a filename, or future
data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping

import numpy as np
from scipy import linalg
from scipy.stats import chi2 as chi2_distribution

from .phase3a1_estimation import A1LinearSystem
from .phase3a2_estimation import ScalarAdaptationResult


@dataclass(frozen=True)
class PriorGateRule:
    name: str
    max_innovation_p_value: float | None
    min_prior_z: float | None
    max_conditional_se_a: float | None
    max_latest_release_age_s: float | None
    max_abs_a_update: float
    min_independent_contrasts: int


@dataclass
class F1Innovation:
    a_prior: float
    prior_std: float
    chi2: float
    dof: int
    p_value: float
    nuisance_rank: int
    n_obs_per_axis: int
    n_independent_contrasts: int
    residual_rms: float
    chi2_per_dof: float
    x_norm: float
    noise_variance_estimated: bool
    residual_dof_identifiable: bool
    effective_rank: int


def load_prior_gate_rules(config: Any) -> dict[str, PriorGateRule]:
    rules: dict[str, PriorGateRule] = {}
    for item in config.gate.get("rules", []):
        rules[str(item["name"])] = PriorGateRule(
            name=str(item["name"]),
            max_innovation_p_value=(
                None
                if item.get("max_innovation_p_value") is None
                else float(item["max_innovation_p_value"])
            ),
            min_prior_z=(
                None if item.get("min_prior_z") is None else float(item["min_prior_z"])
            ),
            max_conditional_se_a=(
                None
                if item.get("max_conditional_se_a") is None
                else float(item["max_conditional_se_a"])
            ),
            max_latest_release_age_s=(
                None
                if item.get("max_latest_release_age_s") is None
                else float(item["max_latest_release_age_s"])
            ),
            max_abs_a_update=float(item.get("max_abs_a_update", 3.0)),
            min_independent_contrasts=int(item.get("min_independent_contrasts", 1)),
        )
    return rules


def _f1_innovation(
    system: A1LinearSystem,
    *,
    a_prior: float,
    prior_std: float,
) -> F1Innovation:
    n = int(system.n_obs_per_axis)
    y_w = np.asarray(system.whitening @ system.y_residual, dtype=float)
    x_w = np.asarray(system.whitening @ system.X_a, dtype=float).reshape(-1)
    z_w = (
        np.asarray(system.whitening @ system.X_z, dtype=float)
        if system.X_z.shape[1]
        else np.zeros((y_w.size, 0), dtype=float)
    )
    if z_w.shape[1]:
        u = linalg.null_space(z_w.T)
    else:
        u = np.eye(y_w.size, dtype=float)
    r_u = u.T @ (y_w - float(a_prior) * x_w)
    x_u = u.T @ x_w
    prior_variance = float(prior_std) ** 2
    # Woodbury form of (I + prior_variance * x_u x_u^T)^-1.
    denom = 1.0 + prior_variance * float(np.dot(x_u, x_u))
    chi2_value = float(np.dot(r_u, r_u) - prior_variance * (np.dot(x_u, r_u) ** 2) / denom)
    dof = int(u.shape[1])
    p_value = float(chi2_distribution.sf(chi2_value, dof)) if dof > 0 else float("nan")
    residual_rms = float(np.sqrt(np.mean(r_u**2))) if r_u.size else float("nan")
    return F1Innovation(
        a_prior=float(a_prior),
        prior_std=float(prior_std),
        chi2=chi2_value,
        dof=dof,
        p_value=p_value,
        nuisance_rank=int(y_w.size - dof),
        n_obs_per_axis=n,
        n_independent_contrasts=int(system.n_independent_contrasts),
        residual_rms=residual_rms,
        chi2_per_dof=float(chi2_value / dof) if dof > 0 else float("nan"),
        x_norm=float(np.linalg.norm(x_u)),
        noise_variance_estimated=False,
        residual_dof_identifiable=bool(system.n_independent_contrasts > 1),
        effective_rank=dof,
    )


def f1_predictive_innovation(
    system: A1LinearSystem,
    *,
    a_prior: float,
    prior_std: float,
) -> F1Innovation:
    """F1 predictive innovation chi-square with known covariance/prior."""

    return _f1_innovation(system, a_prior=float(a_prior), prior_std=float(prior_std))


def _prior_z(
    *,
    a_fit: float,
    a_prior: float,
    conditional_se: float,
    prior_std: float,
) -> float:
    denominator = float(conditional_se) ** 2 + float(prior_std) ** 2
    if not np.isfinite(denominator) or denominator <= 0.0:
        return 0.0
    return float(abs(float(a_fit) - float(a_prior)) / np.sqrt(denominator))


def apply_prior_gate(
    f3_result: ScalarAdaptationResult,
    *,
    rule: PriorGateRule,
    f1_innovation: F1Innovation,
    measurement_summary: Mapping[str, Any],
    prior_std: float,
    prior_n_runs: int,
    min_prior_runs: int,
) -> ScalarAdaptationResult:
    """Apply the causal gate; rejection returns the exact F1 prior strength."""

    fallback_reason = ""
    acceptance_reason = "accepted_prior_gate"
    z_prior = _prior_z(
        a_fit=float(f3_result.a_fit),
        a_prior=float(f3_result.prior_mean),
        conditional_se=float(f3_result.conditional_se_a),
        prior_std=float(prior_std),
    )
    latest_release_age = float(
        measurement_summary.get("latest_release_age_s", float("nan"))
    )
    f3_fallback = bool(f3_result.fallback)
    if f3_fallback:
        fallback_reason = f"gate_f3_fallback:{f3_result.fallback_reason}"
        acceptance_reason = "fallback_prior_gate_f3"
    elif int(prior_n_runs) < int(min_prior_runs):
        fallback_reason = "gate_prior_unreliable"
        acceptance_reason = "fallback_prior_gate_prior_unreliable"
    elif not np.isfinite(f1_innovation.chi2) or not np.isfinite(f1_innovation.p_value):
        fallback_reason = "gate_nonfinite"
        acceptance_reason = "fallback_prior_gate_nonfinite"
    elif f1_innovation.dof <= 0:
        fallback_reason = "gate_no_innovation_dof"
        acceptance_reason = "fallback_prior_gate_no_dof"
    elif int(f3_result.n_independent_contrasts) < int(rule.min_independent_contrasts):
        fallback_reason = "gate_insufficient_contrasts"
        acceptance_reason = "fallback_prior_gate_contrasts"
    elif (
        rule.max_innovation_p_value is not None
        and not (float(f1_innovation.p_value) <= float(rule.max_innovation_p_value))
    ):
        fallback_reason = "gate_innovation_not_significant"
        acceptance_reason = "fallback_prior_gate_innovation"
    elif (
        rule.min_prior_z is not None
        and not (float(z_prior) >= float(rule.min_prior_z))
    ):
        fallback_reason = "gate_prior_z"
        acceptance_reason = "fallback_prior_gate_prior_z"
    elif (
        rule.max_conditional_se_a is not None
        and (
            not np.isfinite(f3_result.conditional_se_a)
            or float(f3_result.conditional_se_a) > float(rule.max_conditional_se_a)
        )
    ):
        fallback_reason = "gate_insufficient_excitation"
        acceptance_reason = "fallback_prior_gate_excitation"
    elif (
        rule.max_latest_release_age_s is not None
        and np.isfinite(latest_release_age)
        and float(latest_release_age) > float(rule.max_latest_release_age_s)
    ):
        fallback_reason = "gate_observation_age"
        acceptance_reason = "fallback_prior_gate_observation_age"
    elif abs(float(f3_result.a_fit) - float(f3_result.prior_mean)) > float(
        rule.max_abs_a_update
    ):
        fallback_reason = "gate_instability_a"
        acceptance_reason = "fallback_prior_gate_instability_a"
    if fallback_reason:
        a_issued = float(f3_result.prior_mean)
        fallback = True
    else:
        a_issued = float(f3_result.a_issued)
        fallback = False
    diagnostics = dict(f3_result.diagnostics)
    diagnostics.update(
        {
            "f1_innovation_chi2": float(f1_innovation.chi2),
            "f1_innovation_dof": int(f1_innovation.dof),
            "f1_innovation_p_value": float(f1_innovation.p_value),
            "f1_innovation_nuisance_rank": int(f1_innovation.nuisance_rank),
            "f1_innovation_x_norm": float(f1_innovation.x_norm),
            "f1_innovation_residual_rms": float(f1_innovation.residual_rms),
            "f1_innovation_chi2_per_dof": float(f1_innovation.chi2_per_dof),
            "f1_innovation_noise_variance_estimated": bool(
                f1_innovation.noise_variance_estimated
            ),
            "f1_innovation_residual_dof_identifiable": bool(
                f1_innovation.residual_dof_identifiable
            ),
            "prior_z": float(z_prior),
            "calibration_prior_std": float(prior_std),
            "calibration_prior_n_runs": int(prior_n_runs),
            "gate_acceptance_reason": acceptance_reason,
            "gate_decision": bool(not fallback),
            "f3_accepted_before_gate": bool(not f3_fallback),
        }
    )
    return replace(
        f3_result,
        rule_name=rule.name,
        a_issued=float(a_issued),
        fallback=bool(fallback),
        fallback_reason=fallback_reason,
        acceptance_reason=acceptance_reason,
        diagnostics=diagnostics,
    )


def gate_diagnostics_dict(result: ScalarAdaptationResult) -> dict[str, Any]:
    return {
        "f1_innovation_chi2": result.diagnostics.get("f1_innovation_chi2"),
        "f1_innovation_dof": result.diagnostics.get("f1_innovation_dof"),
        "f1_innovation_p_value": result.diagnostics.get("f1_innovation_p_value"),
        "prior_z": result.diagnostics.get("prior_z"),
        "calibration_prior_std": result.diagnostics.get("calibration_prior_std"),
        "calibration_prior_n_runs": result.diagnostics.get("calibration_prior_n_runs"),
        "gate_decision": result.diagnostics.get("gate_decision"),
        "f3_accepted_before_gate": result.diagnostics.get("f3_accepted_before_gate"),
    }


def rule_as_dict(rule: PriorGateRule) -> dict[str, Any]:
    return asdict(rule)
