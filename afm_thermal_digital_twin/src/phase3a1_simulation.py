"""Controlled matched-set generation for Phase 3A.1.

The study changes only the mechanical interaction strength while holding the
protocol, thermal states, initial conditions, observation times, and shared
noise streams fixed.  Strength is constant within each synthetic run.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .configuration import load_instrument_configs
from .drift_model import drift_at_times
from .phase3_simulation import (
    Phase3Instruments,
    XYHistory,
    build_phase3_instruments,
    dense_xy_history,
    load_phase3_protocols,
    protocol_cycle,
    sparse_frame_xy_history,
    stable_seed,
    temperature_history,
)
from .synthetic_benchmark import GroundTruthRun, simulate_ground_truth


@dataclass
class A1History:
    """A causal relative-XY history with its observation covariance model."""

    name: str
    history: XYHistory
    covariance_x_nm2: np.ndarray
    covariance_y_nm2: np.ndarray
    z_axis_nuisance: np.ndarray | None = None
    independent_contrasts_per_axis: int = 0
    reference_noise_std_nm: float = 0.0
    frame_noise_std_nm: tuple[float, float] = (0.0, 0.0)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.history.values_nm.shape[0]
        for name, cov in (
            ("covariance_x_nm2", self.covariance_x_nm2),
            ("covariance_y_nm2", self.covariance_y_nm2),
        ):
            arr = np.asarray(cov, dtype=float)
            if arr.shape != (n, n):
                raise ValueError(f"{name} must have shape ({n}, {n})")
            object.__setattr__(self, name, arr)
        if self.z_axis_nuisance is not None:
            z = np.asarray(self.z_axis_nuisance, dtype=float)
            if z.ndim != 2 or z.shape[0] != n:
                raise ValueError("z_axis_nuisance must have shape (n_obs, n_nuisance)")
            object.__setattr__(self, "z_axis_nuisance", z)


@dataclass
class A1RunSpec:
    """One latent run in a matched Phase 3A.1 group."""

    group_id: str
    run_id: str
    protocol_name: str
    kind: str
    strength_name: str
    strength_value: float
    member: str
    base_strength_name: str
    truth: GroundTruthRun
    seeds: dict[str, int]
    hidden_sign: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class A1PriorCalibrationSpec:
    """One independent prior-run calibration trajectory."""

    strength_name: str
    strength_value: float
    protocol_name: str
    replicate: int
    truth: GroundTruthRun
    seed: int
    run_id: str


def _group_seeds(
    config: Any,
    *,
    group_index: int,
    seed_namespace: str,
) -> dict[str, int]:
    if seed_namespace == "exploratory":
        # Extend the original Phase 3A temperature group's latent/noise streams.
        base = int(config.exploratory_seed)
        temperature = stable_seed(base, "eval", "temperature_coupling", group_index, "temperature")
        dense = stable_seed(base, "eval", "temperature_coupling", group_index, "xy_dense")
        sparse = stable_seed(base, "eval", "temperature_coupling", group_index, "xy_sparse")
        reference = stable_seed(base, "phase3a1", "reference", group_index)
    elif seed_namespace == "replication":
        base = int(config.random_seed)
        temperature = stable_seed(base, "phase3a1", "replication", group_index, "temperature")
        dense = stable_seed(base, "phase3a1", "replication", group_index, "xy_dense")
        sparse = stable_seed(base, "phase3a1", "replication", group_index, "xy_sparse")
        reference = stable_seed(base, "phase3a1", "replication", group_index, "reference")
    else:
        raise ValueError(f"Unknown seed namespace {seed_namespace!r}")
    return {
        "temperature": int(temperature),
        "dense": int(dense),
        "sparse": int(sparse),
        "reference": int(reference),
    }


def _truth_for_strength(
    program: Any,
    i0: Any,
    strength_1_per_K: float,
) -> GroundTruthRun:
    if abs(float(strength_1_per_K)) <= 0.0:
        # The matched base truth is structurally the same base used by the
        # temperature-dependent generator at f=0; it is used here for the
        # hidden-frame pair, which requires the five-feature form.
        from .phase3_simulation import simulate_nominal_truth

        return simulate_nominal_truth(
            program,
            i0.thermal,
            i0.coupling_matrix_nm_per_K,
            instrument_id="I0",
        )
    from .phase3_simulation import simulate_temperature_coupling_truth

    return simulate_temperature_coupling_truth(
        program,
        i0.thermal,
        i0.coupling_matrix_nm_per_K,
        strength_1_per_K=float(strength_1_per_K),
        instrument_id="I0",
    )


def paired_frame_perturbation_interaction(
    truth: GroundTruthRun,
    *,
    strength_1_per_K: float,
    t0_s: float,
    L_s: float,
    a_K: float,
    sign: float,
) -> GroundTruthRun:
    """Add a hidden-frame perturbation to a temperature-dependent truth.

    The interaction column also multiplies the frame state, so the
    perturbation's displacement contribution is
    ``[B[:,frame] + f B[:,frame] theta0(t)] delta(t)``.  This is the exact
    generator form for a strength-changing run plus a hidden frame mode.
    """

    if sign not in (-1.0, 1.0):
        raise ValueError("sign must be +1 or -1")
    theta = np.asarray(truth.theta, dtype=float)
    if theta.shape[1] != 10:
        raise ValueError("Interaction-aware perturbation requires ten features")
    times = np.asarray(truth.time_s, dtype=float)
    onset = float(t0_s - L_s)
    tau = float(truth.thermal_config.tau_frame_s)
    delta = np.zeros_like(times)
    active = times >= onset - 1.0e-12
    delta[active] = float(sign) * float(a_K) * np.exp((float(t0_s) - times[active]) / tau)
    theta0 = theta[:, 0]
    new_theta = theta.copy()
    new_theta[:, 3] = new_theta[:, 3] + delta
    new_theta[:, 8] = new_theta[:, 8] + theta0 * delta
    coupling = np.asarray(truth.coupling_matrix, dtype=float)
    drift = truth.drift_nm + (
        coupling[:, 3][None, :] * delta[:, None]
        + coupling[:, 8][None, :] * (theta0 * delta)[:, None]
    )
    hidden = None if truth.hidden_states_C is None else truth.hidden_states_C.copy()
    if hidden is not None:
        hidden[:, 4] = hidden[:, 4] + delta
    metadata = dict(truth.metadata)
    metadata.update(
        {
            "paired_frame_sign": float(sign),
            "paired_frame_a_K": float(a_K),
            "paired_frame_L_s": float(L_s),
            "combined_strength_1_per_K": float(strength_1_per_K),
        }
    )
    return GroundTruthRun(
        time_s=truth.time_s.copy(),
        stage_temperature_C=truth.stage_temperature_C.copy(),
        sensor_true_C=truth.sensor_true_C.copy(),
        drift_nm=drift,
        velocity_nm_s=truth.velocity_nm_s.copy(),
        theta=new_theta,
        feature_names=truth.feature_names,
        coupling_matrix=coupling,
        thermal_config=truth.thermal_config,
        instrument_id=truth.instrument_id,
        protocol_name=truth.protocol_name,
        category=truth.category,
        hidden_states_C=hidden,
        extra_state_values=truth.extra_state_values,
        metadata=metadata,
    )


def build_a1_groups(
    project_root: str | Path,
    config: Any,
    *,
    n_groups: int,
    seed_namespace: str,
    protocols: Mapping[str, Any],
    i0: Any,
) -> list[A1RunSpec]:
    """Build matched groups with strength levels, hidden pairs and combined pairs."""

    runs: list[A1RunSpec] = []
    for g in range(int(n_groups)):
        protocol_name = protocol_cycle(config.development_protocol_cycle, g)
        protocol = protocols[protocol_name]
        seeds = _group_seeds(
            config, group_index=g, seed_namespace=seed_namespace
        )
        group_id = f"a1_{seed_namespace}|G{g:03d}"
        truths: dict[str, GroundTruthRun] = {}
        for label, value in config.strength_groups_1_per_K:
            truth = _truth_for_strength(protocol, i0, float(value))
            truths[label] = truth
            runs.append(
                A1RunSpec(
                    group_id=group_id,
                    run_id=f"{group_id}|strength|{label}",
                    protocol_name=protocol_name,
                    kind="strength",
                    strength_name=label,
                    strength_value=float(value),
                    member=label,
                    base_strength_name=label,
                    truth=truth,
                    seeds=seeds,
                )
            )
        zero_label = next(name for name, value in config.strength_groups_1_per_K if float(value) == 0.0)
        zero_truth = truths[zero_label]
        for sign, member in ((1.0, "plus"), (-1.0, "minus")):
            truth = paired_frame_perturbation_interaction(
                zero_truth,
                strength_1_per_K=0.0,
                t0_s=config.t0_s,
                L_s=config.paired_L_s,
                a_K=config.paired_a_K,
                sign=sign,
            ) if zero_truth.theta.shape[1] == 10 else _paired_nominal(
                zero_truth, config, sign
            )
            runs.append(
                A1RunSpec(
                    group_id=group_id,
                    run_id=f"{group_id}|hidden_nominal|{member}",
                    protocol_name=protocol_name,
                    kind="hidden_nominal",
                    strength_name=zero_label,
                    strength_value=0.0,
                    member=member,
                    base_strength_name=zero_label,
                    truth=truth,
                    seeds=seeds,
                    hidden_sign=sign,
                )
            )
        combined_label = str(config.combined_strength_group)
        combined_value = float(config.strength_value(combined_label))
        combined_truth = truths[combined_label]
        for sign, member in ((1.0, "plus"), (-1.0, "minus")):
            if combined_truth.theta.shape[1] == 10:
                truth = paired_frame_perturbation_interaction(
                    combined_truth,
                    strength_1_per_K=combined_value,
                    t0_s=config.t0_s,
                    L_s=config.paired_L_s,
                    a_K=config.paired_a_K,
                    sign=sign,
                )
            else:  # pragma: no cover - combined strength is normally nonzero
                truth = _paired_nominal(combined_truth, config, sign)
            runs.append(
                A1RunSpec(
                    group_id=group_id,
                    run_id=f"{group_id}|combined|{member}",
                    protocol_name=protocol_name,
                    kind="combined",
                    strength_name=combined_label,
                    strength_value=combined_value,
                    member=member,
                    base_strength_name=combined_label,
                    truth=truth,
                    seeds=seeds,
                    hidden_sign=sign,
                )
            )
    return runs


def _paired_nominal(truth: GroundTruthRun, config: Any, sign: float) -> GroundTruthRun:
    from .phase3_simulation import paired_frame_perturbation

    return paired_frame_perturbation(
        truth,
        t0_s=config.t0_s,
        L_s=config.paired_L_s,
        a_K=config.paired_a_K,
        sign=sign,
    )


def make_a1_histories(
    run: A1RunSpec,
    config: Any,
) -> dict[str, A1History]:
    """Generate dense, original sparse-window and released-frame histories."""

    temperature = temperature_history(
        run.truth,
        decision_time_s=config.t0_s,
        latency_s=config.temperature_latency_s,
        sigma_C=config.temperature_noise_std_C,
        random_seed=int(run.seeds["temperature"]),
        noise_scale=1.0,
    )
    dense = dense_xy_history(
        run.truth,
        end_time_s=config.t0_s,
        latency_s=config.dense_xy_latency_s,
        sigma_nm=config.xy_noise_std_nm,
        random_seed=int(run.seeds["dense"]),
        noise_scale=1.0,
    )
    sparse_exact = sparse_frame_xy_history(
        run.truth,
        end_time_s=config.t0_s,
        frame_time_s=config.sparse_frame_time_s,
        latency_s=config.sparse_xy_latency_s,
        sigma_nm=config.xy_noise_std_nm,
        random_seed=int(run.seeds["sparse"]),
        noise_scale=1.0,
    )
    # Original 3A no-history case: filter to the 120 s causal window.
    window = config.original_sparse_window_s
    keep = sparse_exact.time_s >= float(config.t0_s) - float(window) - 1.0e-12
    sparse_window = sparse_exact.subset(np.flatnonzero(keep))
    n = sparse_exact.values_nm.shape[0]
    dense_cov = np.diag(np.asarray(config.xy_noise_std_nm, dtype=float) ** 2)
    cov_x_dense = np.diag(np.full(dense.values_nm.shape[0], float(config.xy_noise_std_nm[0]) ** 2))
    cov_y_dense = np.diag(np.full(dense.values_nm.shape[0], float(config.xy_noise_std_nm[1]) ** 2))
    cov_x_sparse = np.diag(np.full(n, float(config.xy_noise_std_nm[0]) ** 2))
    cov_y_sparse = np.diag(np.full(n, float(config.xy_noise_std_nm[1]) ** 2))
    # New released-frame sensitivity track: frame means plus a noisy shared
    # reference frame.  The common reference error is a common-mode nuisance.
    rng = np.random.default_rng(int(run.seeds["reference"]))
    ref_noise = rng.normal(
        0.0,
        float(config.released_sparse_reference_noise_std_nm),
        size=2,
    )
    released_values = sparse_exact.values_nm + ref_noise[None, :]
    released_history = replace(
        sparse_exact,
        values_nm=released_values,
        metadata={
            **dict(sparse_exact.metadata),
            "reference_noise_std_nm": float(config.released_sparse_reference_noise_std_nm),
            "reference_is_noisy": True,
        },
    )
    ref_sigma = float(config.released_sparse_reference_noise_std_nm)
    cov_x_released = cov_x_sparse + (ref_sigma**2) * np.ones((n, n))
    cov_y_released = cov_y_sparse + (ref_sigma**2) * np.ones((n, n))
    z = np.ones((n, 1), dtype=float) if n else np.zeros((0, 1), dtype=float)
    n_contrasts = int(max(0, n - (1 if n else 0)))
    return {
        "temperature": temperature,  # type: ignore[dict-item]
        "dense": A1History(
            name="dense",
            history=dense,
            covariance_x_nm2=cov_x_dense,
            covariance_y_nm2=cov_y_dense,
            z_axis_nuisance=None,
            independent_contrasts_per_axis=int(dense.values_nm.shape[0]),
            reference_noise_std_nm=float(config.dense_reference_noise_std_nm),
            frame_noise_std_nm=tuple(float(v) for v in config.xy_noise_std_nm),
            metadata={"release_policy": "1 s diagnostic; reference t=0 deterministic"},
        ),
        "sparse_window": A1History(
            name="sparse_window",
            history=sparse_window,
            covariance_x_nm2=np.diag(
                np.full(sparse_window.values_nm.shape[0], float(config.xy_noise_std_nm[0]) ** 2)
            ),
            covariance_y_nm2=np.diag(
                np.full(sparse_window.values_nm.shape[0], float(config.xy_noise_std_nm[1]) ** 2)
            ),
            z_axis_nuisance=None,
            independent_contrasts_per_axis=int(sparse_window.values_nm.shape[0]),
            reference_noise_std_nm=float(config.original_sparse_reference_noise_std_nm),
            frame_noise_std_nm=tuple(float(v) for v in config.xy_noise_std_nm),
            metadata={"release_policy": "original 120 s window; no released frame"},
        ),
        "sparse_released": A1History(
            name="sparse_released",
            history=released_history,
            covariance_x_nm2=cov_x_released,
            covariance_y_nm2=cov_y_released,
            z_axis_nuisance=z,
            independent_contrasts_per_axis=n_contrasts,
            reference_noise_std_nm=ref_sigma,
            frame_noise_std_nm=tuple(float(v) for v in config.xy_noise_std_nm),
            metadata={
                "release_policy": "completed frames only; released at frame end + 5 s",
                "reference_policy": "frame 0 mean with a shared noisy reference",
                "extra_acquisition_time_s": 720.0,
                "thermal_history_changed": False,
            },
        ),
    }


def make_prior_calibration_specs(
    config: Any,
    *,
    protocols: Mapping[str, Any],
    i0: Any,
    seed_namespace: str = "prior",
) -> list[A1PriorCalibrationSpec]:
    specs: list[A1PriorCalibrationSpec] = []
    base_seed = int(config.random_seed)
    for label, value in config.strength_groups_1_per_K:
        for protocol_name in config.calibration_protocols:
            protocol = protocols[protocol_name]
            for replicate in range(int(config.prior_calibration_replicates)):
                seed = stable_seed(
                    base_seed,
                    "phase3a1",
                    seed_namespace,
                    label,
                    protocol_name,
                    replicate,
                )
                truth = _truth_for_strength(protocol, i0, float(value))
                specs.append(
                    A1PriorCalibrationSpec(
                        strength_name=label,
                        strength_value=float(value),
                        protocol_name=protocol_name,
                        replicate=int(replicate),
                        truth=truth,
                        seed=int(seed),
                        run_id=f"prior|{label}|{protocol_name}|r{replicate}",
                    )
                )
    return specs
