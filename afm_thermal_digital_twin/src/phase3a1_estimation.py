"""Causal interaction-strength and hidden-mode estimation for Phase 3A.1.

The estimator uses the learned Phase 3A temperature-interaction extension as
``m(t) + a q(t)``.  It never reads simulator coupling matrices.  Hidden frame
and scanner modes are additive displacement decay modes with the preserved M3
time constants and a declared recent support window.  Fitting uses a
measurement-space Gaussian model, whitened covariance, and optional nuisance
columns for shared-reference common offsets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .phase3_forecast import (
    PhysicalModel,
    apply_history_operator,
    load_phase2_frozen_models,
)
from .phase3a1_simulation import A1History


@dataclass
class A1Decomposition:
    """Learned ``m(t) + a q(t)`` decomposition with a nested base."""

    name: str
    thermal_config: Any
    m_base: np.ndarray
    m_interaction: np.ndarray
    q_base: np.ndarray
    q_interaction: np.ndarray
    mode_base: np.ndarray
    source_note: str = ""

    def __post_init__(self) -> None:
        for name in (
            "m_base",
            "m_interaction",
            "q_base",
            "q_interaction",
            "mode_base",
        ):
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.shape != (2, 5):
                raise ValueError(f"{name} must have shape (2, 5)")
            object.__setattr__(self, name, arr)

    @property
    def nominal_base_coupling(self) -> np.ndarray:
        return self.m_base + self.q_base

    @property
    def nominal_interaction_coupling(self) -> np.ndarray:
        return self.m_interaction + self.q_interaction


def load_a1_decompositions(project_root: str | Path) -> dict[str, A1Decomposition]:
    root = Path(project_root).resolve()
    with (root / "results" / "phase3" / "3a" / "calibration_fits.json").open(
        "r", encoding="utf-8"
    ) as handle:
        calibration = json.load(handle)
    nominal = calibration["fits"]["nominal"]
    matched = calibration["fits"]["matched"]
    b0_nom = np.asarray(nominal["base_coupling_nm_per_K"], dtype=float)
    b1_nom = np.asarray(nominal["interaction_coupling_nm_per_K"], dtype=float)
    b0_match = np.asarray(matched["base_coupling_nm_per_K"], dtype=float)
    b1_match = np.asarray(matched["interaction_coupling_nm_per_K"], dtype=float)
    from .phase3_forecast import load_phase2_frozen_models

    thermal = load_phase2_frozen_models(root)["M3"].thermal_config
    zero = np.zeros((2, 5), dtype=float)
    return {
        "nominal_base": A1Decomposition(
            name="nominal_base",
            thermal_config=thermal,
            m_base=b0_nom,
            m_interaction=zero,
            q_base=zero,
            q_interaction=b1_nom,
            mode_base=b0_nom,
            source_note=(
                "a=1 reproduces the Phase 3A nominal-strength extension; "
                "a=0 reproduces its own B0 nested base."
            ),
        ),
        "matched_baseline": A1Decomposition(
            name="matched_baseline",
            thermal_config=thermal,
            m_base=b0_match,
            m_interaction=b1_match,
            q_base=b0_nom - b0_match,
            q_interaction=b1_nom - b1_match,
            mode_base=b0_match,
            source_note=(
                "a=1 reproduces the Phase 3A nominal-strength extension; "
                "a=0 reproduces the matched-strength extension. The difference "
                "includes any fitted baseline shift between the two calibrations."
            ),
        ),
    }


def decomposition_components(
    decomposition: A1Decomposition,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2 or theta.shape[1] != 5:
        raise ValueError("theta must have shape (n_times, 5)")
    features = np.concatenate([theta, theta[:, 0:1] * theta], axis=1)
    m_matrix = np.concatenate(
        [decomposition.m_base, decomposition.m_interaction], axis=1
    )
    q_matrix = np.concatenate(
        [decomposition.q_base, decomposition.q_interaction], axis=1
    )
    return features @ m_matrix.T, features @ q_matrix.T


def hidden_mode_basis_from_decomposition(
    decomposition: A1Decomposition,
    times_s: np.ndarray,
    *,
    decision_time_s: float,
    mode_window_s: float,
) -> np.ndarray:
    times = np.asarray(times_s, dtype=float)
    taus = (
        float(decomposition.thermal_config.tau_frame_s),
        float(decomposition.thermal_config.tau_scanner_s),
    )
    active = times >= float(decision_time_s) - float(mode_window_s) - 1.0e-12
    out = np.zeros((times.size, 2, 2), dtype=float)
    for mode, (col, tau) in enumerate(zip((3, 4), taus)):
        phi = np.exp(-(times - float(decision_time_s)) / tau)
        phi = np.where(active, phi, 0.0)
        out[:, :, mode] = phi[:, None] * decomposition.mode_base[:, col][None, :]
    return out


@dataclass
class A1LinearSystem:
    """Whitened observation equation for one run/track/observation operator."""

    name: str
    y: np.ndarray
    y_residual: np.ndarray
    X_a: np.ndarray
    X_c: np.ndarray
    X_z: np.ndarray
    X: np.ndarray
    covariance: np.ndarray
    whitening: np.ndarray
    n_obs_per_axis: int
    n_independent_contrasts: int
    n_z_per_axis: int
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_columns(self) -> int:
        return int(self.X.shape[1])


@dataclass
class A1FitResult:
    method: str
    a_hat: float
    c_hat: np.ndarray
    z_hat: np.ndarray
    a_posterior_sd: float
    c_posterior_sd: np.ndarray
    fallback: bool
    fallback_reason: str
    acceptance_reason: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class A1ModelBundle:
    extension: PhysicalModel
    m3: PhysicalModel
    nominal: Any
    i0: Any
    protocols: Mapping[str, Any]
    source_note: str


def load_a1_model_bundle(project_root: str | Path) -> A1ModelBundle:
    """Load the frozen 3A extension and the preserved M3/Phase 1 comparators."""

    root = Path(project_root).resolve()
    from .configuration import load_instrument_configs
    from .phase3_simulation import build_phase3_instruments, load_phase3_protocols

    nominal = load_instrument_configs(root / "configs" / "instrument.yaml")
    protocols = load_phase3_protocols(root)
    instruments = build_phase3_instruments(
        root, transfer_instruments=(), transfer_seed=202811
    )
    i0 = instruments.phase2_primary
    models = load_phase2_frozen_models(root)
    with (root / "results" / "phase3" / "3a" / "calibration_fits.json").open(
        "r", encoding="utf-8"
    ) as handle:
        calibration = json.load(handle)
    fit = calibration["fits"]["nominal"]
    extension = PhysicalModel(
        name="A1_extension",
        thermal_config=models["M3"].thermal_config,
        base_coupling=np.asarray(fit["base_coupling_nm_per_K"], dtype=float),
        interaction_coupling=np.asarray(
            fit["interaction_coupling_nm_per_K"], dtype=float
        ),
        axes=("x", "y"),
        z_defined=False,
        source=(
            "Phase 3A nominal-strength calibration fit (learned from calibration "
            "runs only; no simulator coupling matrix copied)"
        ),
        fit_metadata={
            "source": "results/phase3/3a/calibration_fits.json",
            "nominal_strength_1_per_K": 0.005,
        },
    )
    return A1ModelBundle(
        extension=extension,
        m3=models["M3"],
        nominal=nominal,
        i0=i0,
        protocols=protocols,
        source_note=(
            "m(t) and q(t) are the learned extension's base and interaction "
            "components. q was learned at nominal strength on independent "
            "calibration runs; the simulator's hidden coupling matrix was not "
            "copied into the predictor."
        ),
    )


def extension_absolute_components(
    model: PhysicalModel,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``m(t)`` and ``q(t)`` for the learned extension."""

    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2 or theta.shape[1] != 5:
        raise ValueError("theta must have shape (n_times, 5)")
    if model.interaction_coupling is None:
        raise ValueError("Extension model has no interaction component")
    theta_mean = theta[:, 0:1]
    m_abs = theta @ model.base_coupling.T
    q_abs = (theta_mean * theta) @ model.interaction_coupling.T
    return m_abs, q_abs


def hidden_mode_basis_absolute(
    model: PhysicalModel,
    times_s: np.ndarray,
    *,
    decision_time_s: float,
    mode_window_s: float,
) -> np.ndarray:
    """Hidden frame/scanner displacement modes with a recent support window.

    Returns shape ``(n_times, 2, 2)``: axes (X,Y) and two modes.  Values are
    nm per K of hidden-state amplitude.  The modes are zero before
    ``t0 - mode_window_s`` and decay forward/backward from the declared onset
    window, matching a hidden perturbation injected shortly before the scan.
    """

    times = np.asarray(times_s, dtype=float)
    if model.interaction_coupling is None:
        raise ValueError("Extension model required")
    taus = (
        float(model.thermal_config.tau_frame_s),
        float(model.thermal_config.tau_scanner_s),
    )
    active = times >= float(decision_time_s) - float(mode_window_s) - 1.0e-12
    out = np.zeros((times.size, 2, 2), dtype=float)
    for mode, (col, tau) in enumerate(zip((3, 4), taus)):
        phi = np.exp(-(times - float(decision_time_s)) / tau)
        phi = np.where(active, phi, 0.0)
        out[:, :, mode] = phi[:, None] * model.base_coupling[:, col][None, :]
    return out


def _whitening(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cov = np.asarray(covariance, dtype=float)
    vals, vecs = np.linalg.eigh(cov)
    if vals.size == 0:
        return np.zeros((0, 0)), np.zeros(0, dtype=bool)
    tol = max(float(vals.max()) * 1.0e-12, 1.0e-18)
    keep = vals > tol
    if not np.any(keep):
        raise ValueError("Observation covariance has no positive eigenvalues")
    transform = (vecs[:, keep] / np.sqrt(vals[keep])).T
    return transform, keep


def _project_out(
    target: np.ndarray,
    nuisance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if nuisance.size == 0:
        return target.copy(), np.zeros_like(nuisance), np.zeros(0, dtype=float)
    coef, *_ = np.linalg.lstsq(nuisance, target, rcond=None)
    residual = target - nuisance @ coef
    return residual, coef, np.linalg.svd(nuisance, compute_uv=False)


def _build_observation_operator(
    model: PhysicalModel,
    theta_times: np.ndarray,
    theta: np.ndarray,
    history: A1History,
    *,
    decision_time_s: float,
    mode_window_s: float,
) -> dict[str, Any]:
    m_abs, q_abs = extension_absolute_components(model, theta)
    modes_abs = hidden_mode_basis_absolute(
        model,
        theta_times,
        decision_time_s=decision_time_s,
        mode_window_s=mode_window_s,
    )
    h_m_x = apply_history_operator(m_abs[:, 0:1], theta_times, history.history)[:, 0]
    h_m_y = apply_history_operator(m_abs[:, 1:2], theta_times, history.history)[:, 0]
    h_q_x = apply_history_operator(q_abs[:, 0:1], theta_times, history.history)[:, 0]
    h_q_y = apply_history_operator(q_abs[:, 1:2], theta_times, history.history)[:, 0]
    h_d_x = np.stack(
        [
            apply_history_operator(modes_abs[:, 0:1, mode], theta_times, history.history)[:, 0]
            for mode in range(2)
        ],
        axis=1,
    )
    h_d_y = np.stack(
        [
            apply_history_operator(modes_abs[:, 1:2, mode], theta_times, history.history)[:, 0]
            for mode in range(2)
        ],
        axis=1,
    )
    return {
        "m_abs": m_abs,
        "q_abs": q_abs,
        "modes_abs": modes_abs,
        "Hm_x": h_m_x,
        "Hm_y": h_m_y,
        "Hq_x": h_q_x,
        "Hq_y": h_q_y,
        "HD_x": h_d_x,
        "HD_y": h_d_y,
    }


def build_a1_linear_system(
    model: PhysicalModel,
    theta_times: np.ndarray,
    theta: np.ndarray,
    history: A1History,
    *,
    decision_time_s: float,
    mode_window_s: float,
    include_modes: bool = True,
    include_nuisance: bool = True,
    name: str = "",
) -> A1LinearSystem:
    """Build the whitened measurement equation ``y = H m + a H q + H D c + Z b``."""

    n = history.history.values_nm.shape[0]
    obs = _build_observation_operator(
        model,
        theta_times,
        theta,
        history,
        decision_time_s=decision_time_s,
        mode_window_s=mode_window_s,
    )
    y_x = np.asarray(history.history.values_nm[:, 0], dtype=float)
    y_y = np.asarray(history.history.values_nm[:, 1], dtype=float)
    y = np.concatenate([y_x, y_y])
    y_residual = y - np.concatenate([obs["Hm_x"], obs["Hm_y"]])
    x_a = np.concatenate([obs["Hq_x"], obs["Hq_y"]])[:, None]
    if include_modes:
        x_c = np.vstack([obs["HD_x"], obs["HD_y"]])
    else:
        x_c = np.zeros((2 * n, 2), dtype=float)
    if include_nuisance and history.z_axis_nuisance is not None:
        z_axis = np.asarray(history.z_axis_nuisance, dtype=float)
        nz = z_axis.shape[1]
        x_z = np.zeros((2 * n, 2 * nz), dtype=float)
        x_z[:n, :nz] = z_axis
        x_z[n:, nz:] = z_axis
        n_z = 2 * nz
    else:
        x_z = np.zeros((2 * n, 0), dtype=float)
        n_z = 0
    x = np.hstack([x_a, x_c, x_z]) if n else np.zeros((0, 1 + 2 + n_z), dtype=float)
    cov = np.zeros((2 * n, 2 * n), dtype=float)
    cov[:n, :n] = history.covariance_x_nm2
    cov[n:, n:] = history.covariance_y_nm2
    transform, keep = _whitening(cov) if n else (np.zeros((0, 0)), np.zeros(0, dtype=bool))
    y_w = transform @ y_residual if n else np.zeros(0)
    x_w = transform @ x if n else np.zeros((0, x.shape[1]))
    # Diagnostics before regularization.
    idx_a = 0
    idx_c = [1, 2]
    idx_z = list(range(3, 3 + n_z))
    nuisance_cols = idx_c + idx_z
    x_nuisance = x_w[:, nuisance_cols] if nuisance_cols else np.zeros((x_w.shape[0], 0))
    a_perp, _, nuisance_sv = _project_out(x_w[:, idx_a], x_nuisance)
    info = float(np.sum(a_perp * a_perp))
    se = float(1.0 / np.sqrt(info)) if info > 0.0 else float("inf")
    y_perp, _, _ = _project_out(y_w, x_nuisance)
    a_unreg = float(np.sum(a_perp * y_perp) / info) if info > 0.0 else float("nan")
    mode_sv = np.linalg.svd(x_w[:, idx_c], compute_uv=False) if x_w.shape[0] else np.zeros(0)
    full_sv = np.linalg.svd(x_w, compute_uv=False) if x_w.shape[0] else np.zeros(0)
    mode_cond = (
        float(mode_sv[0] / mode_sv[-1])
        if mode_sv.size and mode_sv[-1] > 0.0
        else float("inf")
    )
    diagnostics = {
        "n_obs_per_axis": int(n),
        "n_independent_contrasts": int(history.independent_contrasts_per_axis),
        "n_z_per_axis": int(n_z // 2) if n_z else 0,
        "conditional_information_a": info,
        "conditional_se_a": se,
        "unregularized_a_estimate": a_unreg,
        "mode_singular_values": mode_sv.tolist(),
        "full_singular_values": full_sv.tolist(),
        "mode_condition_number": mode_cond,
        "mode_rank": int(np.sum(mode_sv > max(1.0e-12, (mode_sv.max() if mode_sv.size else 1.0) * 1.0e-10))),
        "nuisance_singular_values": nuisance_sv.tolist(),
        "rank_full": int(np.sum(full_sv > max(1.0e-12, (full_sv.max() if full_sv.size else 1.0) * 1.0e-10))),
        "whitened_dimensions": int(x_w.shape[0]),
    }
    return A1LinearSystem(
        name=name,
        y=y,
        y_residual=y_residual,
        X_a=x_a,
        X_c=x_c,
        X_z=x_z,
        X=x,
        covariance=cov,
        whitening=transform,
        n_obs_per_axis=int(n),
        n_independent_contrasts=int(history.independent_contrasts_per_axis),
        n_z_per_axis=int(n_z // 2) if n_z else 0,
        diagnostics=diagnostics,
        metadata={
            "m_abs": obs["m_abs"],
            "q_abs": obs["q_abs"],
            "modes_abs": obs["modes_abs"],
            "history_name": history.name,
        },
    )


def build_a1_linear_system_decomposition(
    decomposition: A1Decomposition,
    theta_times: np.ndarray,
    theta: np.ndarray,
    history: A1History,
    *,
    decision_time_s: float,
    mode_window_s: float,
    include_modes: bool = True,
    include_nuisance: bool = True,
    name: str = "",
) -> A1LinearSystem:
    """Decomposition-aware version of the whitened A1 measurement equation."""

    n = history.history.values_nm.shape[0]
    m_abs, q_abs = decomposition_components(decomposition, theta)
    modes_abs = hidden_mode_basis_from_decomposition(
        decomposition,
        theta_times,
        decision_time_s=decision_time_s,
        mode_window_s=mode_window_s,
    )
    h_m_x = apply_history_operator(m_abs[:, 0:1], theta_times, history.history)[:, 0]
    h_m_y = apply_history_operator(m_abs[:, 1:2], theta_times, history.history)[:, 0]
    h_q_x = apply_history_operator(q_abs[:, 0:1], theta_times, history.history)[:, 0]
    h_q_y = apply_history_operator(q_abs[:, 1:2], theta_times, history.history)[:, 0]
    h_d_x = np.stack(
        [
            apply_history_operator(modes_abs[:, 0:1, mode], theta_times, history.history)[:, 0]
            for mode in range(2)
        ],
        axis=1,
    )
    h_d_y = np.stack(
        [
            apply_history_operator(modes_abs[:, 1:2, mode], theta_times, history.history)[:, 0]
            for mode in range(2)
        ],
        axis=1,
    )
    y = np.concatenate(
        [
            np.asarray(history.history.values_nm[:, 0], dtype=float),
            np.asarray(history.history.values_nm[:, 1], dtype=float),
        ]
    )
    y_residual = y - np.concatenate([h_m_x, h_m_y])
    x_a = np.concatenate([h_q_x, h_q_y])[:, None]
    x_c = np.vstack([h_d_x, h_d_y]) if include_modes else np.zeros((2 * n, 2))
    if include_nuisance and history.z_axis_nuisance is not None:
        z_axis = np.asarray(history.z_axis_nuisance, dtype=float)
        nz = z_axis.shape[1]
        x_z = np.zeros((2 * n, 2 * nz), dtype=float)
        x_z[:n, :nz] = z_axis
        x_z[n:, nz:] = z_axis
    else:
        x_z = np.zeros((2 * n, 0), dtype=float)
    x = np.hstack([x_a, x_c, x_z]) if n else np.zeros((0, 1 + 2 + x_z.shape[1]), dtype=float)
    cov = np.zeros((2 * n, 2 * n), dtype=float)
    cov[:n, :n] = history.covariance_x_nm2
    cov[n:, n:] = history.covariance_y_nm2
    transform, keep = _whitening(cov) if n else (np.zeros((0, 0)), np.zeros(0, dtype=bool))
    y_w = transform @ y_residual if n else np.zeros(0)
    x_w = transform @ x if n else np.zeros((0, x.shape[1]))
    idx_a = 0
    idx_c = [1, 2]
    idx_z = list(range(3, 3 + x_z.shape[1]))
    nuisance_cols = idx_c + idx_z
    x_nuisance = x_w[:, nuisance_cols] if nuisance_cols else np.zeros((x_w.shape[0], 0))
    a_perp, _, nuisance_sv = _project_out(x_w[:, idx_a], x_nuisance)
    info = float(np.sum(a_perp * a_perp))
    se = float(1.0 / np.sqrt(info)) if info > 0.0 else float("inf")
    y_perp, _, _ = _project_out(y_w, x_nuisance)
    a_unreg = float(np.sum(a_perp * y_perp) / info) if info > 0.0 else float("nan")
    mode_sv = np.linalg.svd(x_w[:, idx_c], compute_uv=False) if x_w.shape[0] else np.zeros(0)
    full_sv = np.linalg.svd(x_w, compute_uv=False) if x_w.shape[0] else np.zeros(0)
    mode_cond = (
        float(mode_sv[0] / mode_sv[-1])
        if mode_sv.size and mode_sv[-1] > 0.0
        else float("inf")
    )
    diagnostics = {
        "n_obs_per_axis": int(n),
        "n_independent_contrasts": int(history.independent_contrasts_per_axis),
        "n_z_per_axis": int(x_z.shape[1] // 2) if x_z.shape[1] else 0,
        "conditional_information_a": info,
        "conditional_se_a": se,
        "unregularized_a_estimate": a_unreg,
        "mode_singular_values": mode_sv.tolist(),
        "full_singular_values": full_sv.tolist(),
        "mode_condition_number": mode_cond,
        "mode_rank": int(
            np.sum(
                mode_sv
                > max(1.0e-12, (mode_sv.max() if mode_sv.size else 1.0) * 1.0e-10)
            )
        ),
        "nuisance_singular_values": nuisance_sv.tolist(),
        "rank_full": int(
            np.sum(
                full_sv
                > max(1.0e-12, (full_sv.max() if full_sv.size else 1.0) * 1.0e-10)
            )
        ),
        "whitened_dimensions": int(x_w.shape[0]),
    }
    return A1LinearSystem(
        name=name,
        y=y,
        y_residual=y_residual,
        X_a=x_a,
        X_c=x_c,
        X_z=x_z,
        X=x,
        covariance=cov,
        whitening=transform,
        n_obs_per_axis=int(n),
        n_independent_contrasts=int(history.independent_contrasts_per_axis),
        n_z_per_axis=int(x_z.shape[1] // 2) if x_z.shape[1] else 0,
        diagnostics=diagnostics,
        metadata={
            "decomposition": decomposition.name,
            "m_abs": m_abs,
            "q_abs": q_abs,
            "modes_abs": modes_abs,
            "history_name": history.name,
        },
    )


def extension_forecast_xy_decomposition(
    decomposition: A1Decomposition,
    theta_query: np.ndarray,
    theta_t0: np.ndarray,
    query_times_s: np.ndarray,
    *,
    decision_time_s: float,
    a: float,
    c: np.ndarray,
    mode_window_s: float,
) -> np.ndarray:
    query = np.asarray(query_times_s, dtype=float)
    theta_query = np.asarray(theta_query, dtype=float)
    theta_t0 = np.asarray(theta_t0, dtype=float).reshape(5)
    m_query, q_query = decomposition_components(decomposition, theta_query)
    m_t0, q_t0 = decomposition_components(decomposition, theta_t0[None, :])
    mode_query = hidden_mode_basis_from_decomposition(
        decomposition,
        query,
        decision_time_s=decision_time_s,
        mode_window_s=mode_window_s,
    )
    mode_t0 = hidden_mode_basis_from_decomposition(
        decomposition,
        np.asarray([decision_time_s], dtype=float),
        decision_time_s=decision_time_s,
        mode_window_s=mode_window_s,
    )[0]
    out = (
        (m_query - m_t0)
        + float(a) * (q_query - q_t0)
        + np.einsum("nam,m->na", mode_query - mode_t0[None, :, :], np.asarray(c, dtype=float))
    )
    out[np.abs(query - float(decision_time_s)) <= 1.0e-12] = 0.0
    return out


def _subset_design(
    system: A1LinearSystem,
    method: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return whitened design and target for a reduced/full method."""

    if system.n_obs_per_axis == 0:
        return np.zeros((0, 0)), np.zeros(0), []
    y_w = system.whitening @ system.y_residual
    cols: list[np.ndarray] = []
    names: list[str] = []
    if method in {"scalar", "combined", "combined_hard", "adaptive"}:
        cols.append(system.X_a)
        names.append("a")
    if method in {"modes", "combined", "combined_hard", "adaptive"}:
        cols.extend([system.X_c[:, 0:1], system.X_c[:, 1:2]])
        names.extend(["c_frame", "c_scanner"])
    if system.n_z_per_axis or system.X_z.shape[1]:
        cols.append(system.X_z)
        names.extend([f"z_{i}" for i in range(system.X_z.shape[1])])
    x = np.hstack(cols) if cols else np.zeros((system.whitening.shape[0], 0))
    x_w = system.whitening @ x
    return x_w, y_w, names


def _solve_with_prior(
    x_w: np.ndarray,
    y_w: np.ndarray,
    names: Sequence[str],
    *,
    prior_a_mean: float,
    prior_a_std: float,
    prior_c_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve Gaussian penalized least squares and return coefficients/covariance."""

    n_prior = 0
    aug_rows: list[np.ndarray] = []
    aug_targets: list[float] = []
    for j, name in enumerate(names):
        if name == "a":
            row = np.zeros(x_w.shape[1], dtype=float)
            row[j] = 1.0 / float(prior_a_std)
            aug_rows.append(row)
            aug_targets.append(float(prior_a_mean) / float(prior_a_std))
            n_prior += 1
        elif name.startswith("c_"):
            row = np.zeros(x_w.shape[1], dtype=float)
            row[j] = 1.0 / float(prior_c_std)
            aug_rows.append(row)
            aug_targets.append(0.0)
            n_prior += 1
    design = np.vstack([x_w] + aug_rows) if aug_rows else x_w
    target = np.concatenate([y_w, np.asarray(aug_targets, dtype=float)]) if aug_rows else y_w
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    gram = design.T @ design
    cov = np.linalg.pinv(gram)
    return coef, cov


def fit_method(
    system: A1LinearSystem,
    method: str,
    *,
    prior_a_mean: float,
    prior_a_std: float,
    prior_c_std: float,
) -> tuple[A1FitResult, dict[str, Any]]:
    """Fit one method and return coefficients plus posterior uncertainties."""

    x_w, y_w, names = _subset_design(system, method)
    coef, cov = _solve_with_prior(
        x_w,
        y_w,
        names,
        prior_a_mean=prior_a_mean,
        prior_a_std=prior_a_std,
        prior_c_std=prior_c_std,
    )
    a_hat = 0.0
    c_hat = np.zeros(2, dtype=float)
    z_count = int(system.X_z.shape[1])
    z_hat = np.zeros(z_count, dtype=float)
    sds = np.sqrt(np.maximum(np.diag(cov), 0.0))
    for j, name in enumerate(names):
        if name == "a":
            a_hat = float(coef[j])
        elif name == "c_frame":
            c_hat[0] = float(coef[j])
        elif name == "c_scanner":
            c_hat[1] = float(coef[j])
        elif name.startswith("z_"):
            z_hat[int(name.split("_")[1])] = float(coef[j])
    result = A1FitResult(
        method=method,
        a_hat=a_hat,
        c_hat=c_hat,
        z_hat=z_hat,
        a_posterior_sd=float(sds[names.index("a")]) if "a" in names else 0.0,
        c_posterior_sd=np.asarray(
            [sds[names.index("c_frame")] if "c_frame" in names else 0.0,
             sds[names.index("c_scanner")] if "c_scanner" in names else 0.0]
        ),
        fallback=False,
        fallback_reason="",
        acceptance_reason="",
        diagnostics=dict(system.diagnostics),
    )
    return result, {"names": list(names), "coef": coef.tolist(), "posterior_sd": sds.tolist()}


def fit_a1_candidates(
    system: A1LinearSystem,
    *,
    prior_a_mean: float,
    prior_a_std: float,
    prior_c_std: float,
    min_independent_contrasts: int,
    max_conditional_se_a: float,
    max_abs_a_deviation: float,
    max_abs_mode_K: float,
    max_mode_condition_number: float,
    hard_rejection_sd_a: float,
    hard_rejection_sd_mode: float,
    deployable_mode_policy: str = "scalar_only",
    min_abs_a_update: float = 0.1,
) -> dict[str, A1FitResult]:
    """Fit scalar-only, modes-only, combined, hard-gated and adaptive variants."""

    results: dict[str, A1FitResult] = {}
    for method in ("scalar", "modes", "combined"):
        result, _ = fit_method(
            system,
            method,
            prior_a_mean=prior_a_mean,
            prior_a_std=prior_a_std,
            prior_c_std=prior_c_std,
        )
        results[method] = result
    # Hard rejection uses the combined fit but a declared trust region.
    hard, _ = fit_method(
        system,
        "combined_hard",
        prior_a_mean=prior_a_mean,
        prior_a_std=prior_a_std,
        prior_c_std=prior_c_std,
    )
    hard.fallback = False
    hard.fallback_reason = ""
    hard.acceptance_reason = "accepted_combined_hard"
    if (
        system.n_obs_per_axis == 0
        or system.n_independent_contrasts < int(min_independent_contrasts)
    ):
        hard.fallback = True
        hard.fallback_reason = "no_data"
        hard.acceptance_reason = "fallback_no_data"
    else:
        if not np.isfinite(system.diagnostics["conditional_se_a"]) or system.diagnostics[
            "conditional_se_a"
        ] > float(max_conditional_se_a):
            hard.fallback = True
            hard.fallback_reason = "insufficient_excitation"
            hard.acceptance_reason = "fallback_insufficient_excitation"
        if abs(hard.a_hat - prior_a_mean) > float(hard_rejection_sd_a) * max(
            float(system.diagnostics["conditional_se_a"]), 1.0e-12
        ):
            hard.fallback = True
            hard.fallback_reason = "instability_a"
            hard.acceptance_reason = "fallback_instability_a"
        if float(np.max(np.abs(hard.c_hat))) > float(hard_rejection_sd_mode) * float(
            prior_c_std
        ):
            hard.fallback = True
            hard.fallback_reason = "instability_mode"
            hard.acceptance_reason = "fallback_instability_mode"
    results["combined_hard"] = hard

    # Deployable transport policy.  The pre-specified deployment policy for
    # Phase 3A.1 is scalar-only: hidden decay modes are retained as diagnostics
    # because they are not separately identifiable from the learned baseline /
    # interaction mismatch in the exploratory development data.
    scalar = results["scalar"]
    if deployable_mode_policy == "scalar_only":
        adaptive = A1FitResult(
            method="adaptive_scalar",
            a_hat=scalar.a_hat,
            c_hat=np.zeros(2, dtype=float),
            z_hat=scalar.z_hat.copy(),
            a_posterior_sd=scalar.a_posterior_sd,
            c_posterior_sd=np.zeros(2, dtype=float),
            fallback=False,
            fallback_reason="",
            acceptance_reason="accepted_scalar_only",
            diagnostics=dict(scalar.diagnostics),
        )
        if system.n_obs_per_axis == 0:
            adaptive.fallback = True
            adaptive.fallback_reason = "no_data"
            adaptive.acceptance_reason = "fallback_no_data"
        elif system.n_independent_contrasts < int(min_independent_contrasts):
            adaptive.fallback = True
            adaptive.fallback_reason = "insufficient_contrasts"
            adaptive.acceptance_reason = "fallback_insufficient_contrasts"
        elif (
            not np.isfinite(system.diagnostics["conditional_se_a"])
            or system.diagnostics["conditional_se_a"] > float(max_conditional_se_a)
        ):
            adaptive.fallback = True
            adaptive.fallback_reason = "insufficient_excitation"
            adaptive.acceptance_reason = "fallback_insufficient_excitation"
        elif abs(adaptive.a_hat - prior_a_mean) < float(min_abs_a_update):
            adaptive.fallback = True
            adaptive.fallback_reason = "matched_deadband"
            adaptive.acceptance_reason = "fallback_matched_deadband"
        elif abs(adaptive.a_hat - prior_a_mean) > float(max_abs_a_deviation):
            adaptive.fallback = True
            adaptive.fallback_reason = "instability_a"
            adaptive.acceptance_reason = "fallback_instability_a"
    else:
        adaptive, _ = fit_method(
            system,
            "combined",
            prior_a_mean=prior_a_mean,
            prior_a_std=prior_a_std,
            prior_c_std=prior_c_std,
        )
        adaptive.method = "adaptive_combined"
        adaptive.acceptance_reason = "accepted_combined"
        if system.n_obs_per_axis == 0:
            adaptive.fallback = True
            adaptive.fallback_reason = "no_data"
            adaptive.acceptance_reason = "fallback_no_data"
        elif system.n_independent_contrasts < int(min_independent_contrasts):
            adaptive.fallback = True
            adaptive.fallback_reason = "insufficient_contrasts"
            adaptive.acceptance_reason = "fallback_insufficient_contrasts"
        elif (
            not np.isfinite(system.diagnostics["conditional_se_a"])
            or system.diagnostics["conditional_se_a"] > float(max_conditional_se_a)
        ):
            adaptive.fallback = True
            adaptive.fallback_reason = "insufficient_excitation"
            adaptive.acceptance_reason = "fallback_insufficient_excitation"
        elif system.diagnostics["mode_rank"] < 2 or system.diagnostics[
            "mode_condition_number"
        ] > float(max_mode_condition_number):
            adaptive.fallback = True
            adaptive.fallback_reason = "mode_confounding"
            adaptive.acceptance_reason = "fallback_mode_confounding"
        elif abs(adaptive.a_hat - prior_a_mean) > float(max_abs_a_deviation):
            adaptive.fallback = True
            adaptive.fallback_reason = "instability_a"
            adaptive.acceptance_reason = "fallback_instability_a"
        elif float(np.max(np.abs(adaptive.c_hat))) > float(max_abs_mode_K):
            adaptive.fallback = True
            adaptive.fallback_reason = "instability_mode"
            adaptive.acceptance_reason = "fallback_instability_mode"
    results["adaptive"] = adaptive
    return results


def extension_forecast_xy(
    model: PhysicalModel,
    theta_query: np.ndarray,
    theta_t0: np.ndarray,
    query_times_s: np.ndarray,
    *,
    decision_time_s: float,
    a: float,
    c: np.ndarray,
    mode_window_s: float,
) -> np.ndarray:
    """Forecast XY increments for the extension decomposition.

    ``m`` is the learned extension base, ``q`` its interaction component, and
    ``a``/``c`` the estimated strength and hidden-mode amplitudes.  The result
    is exactly zero at the decision origin.
    """

    query = np.asarray(query_times_s, dtype=float)
    theta_query = np.asarray(theta_query, dtype=float)
    theta_t0 = np.asarray(theta_t0, dtype=float).reshape(5)
    m_query, q_query = extension_absolute_components(model, theta_query)
    m_t0, q_t0 = extension_absolute_components(model, theta_t0[None, :])
    mode_query = hidden_mode_basis_absolute(
        model,
        query,
        decision_time_s=decision_time_s,
        mode_window_s=mode_window_s,
    )
    mode_t0 = hidden_mode_basis_absolute(
        model,
        np.asarray([decision_time_s], dtype=float),
        decision_time_s=decision_time_s,
        mode_window_s=mode_window_s,
    )[0]
    out = (
        (m_query - m_t0)
        + float(a) * (q_query - q_t0)
        + np.einsum("nam,m->na", mode_query - mode_t0[None, :, :], np.asarray(c, dtype=float))
    )
    out[np.abs(query - float(decision_time_s)) <= 1.0e-12] = 0.0
    return out
