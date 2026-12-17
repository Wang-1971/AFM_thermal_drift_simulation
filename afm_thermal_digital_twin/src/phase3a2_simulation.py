"""Synthetic Phase 3A.2 instruments, strength profiles, and run groups.

The supported scalar interaction parameterization is retained.  The benchmark
adds independent instrument realizations and time-varying interaction strength
profiles while keeping all ground-truth strengths outside the estimator inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .phase3_simulation import (
    Phase3Instruments,
    stable_seed,
    simulate_nominal_truth,
    simulate_temperature_coupling_truth,
)
from .synthetic_benchmark import GroundTruthRun
from .phase3a2_config import Phase3A2Config


@dataclass
class Phase3A2Instrument:
    """A declared independent synthetic instrument realization."""

    instrument_id: str
    split: str
    thermal: Any
    coupling_matrix_nm_per_K: np.ndarray
    hidden_perturbed: bool = False
    is_baseline: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Phase3A2RunSpec:
    """One evaluation run; metadata and truth are evaluation-only."""

    group_id: str
    run_id: str
    instrument_id: str
    protocol_name: str
    split: str
    category: str
    subcategory: str
    level_name: str
    f_level_1_per_K: float
    f_run_offset_1_per_K: float
    truth: GroundTruthRun
    seeds: dict[str, int]
    prior_key: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Phase3A2PriorSpec:
    """One completed prior-run calibration trajectory."""

    prior_key: str
    instrument_id: str
    split: str
    level_name: str
    f_level_1_per_K: float
    protocol_name: str
    replicate: int
    truth: GroundTruthRun
    seeds: dict[str, int]
    run_id: str
    measurement_name: str


def build_phase3a2_instruments(
    service: Any,
    config: Phase3A2Config,
    *,
    split: str,
    n_instruments: int | None = None,
) -> list[Phase3A2Instrument]:
    """Build I0 plus independent perturbations for one split."""

    if split not in {"development", "evaluation"}:
        raise ValueError("split must be 'development' or 'evaluation'")
    base = service.i0
    base_thermal = base.thermal
    base_coupling = np.asarray(base.coupling_matrix_nm_per_K, dtype=float)
    seed_base = int(
        config.development_seed if split == "development" else config.evaluation_seed
    )
    thermal_range = list(config.instrument.get("thermal_scale_range", [0.95, 1.05]))
    coupling_range = list(config.instrument.get("coupling_scale_range", [0.97, 1.03]))
    n_variants = int(config.instrument.get("n_variants_per_split", 5))
    if n_instruments is not None:
        n_variants = max(0, int(n_instruments) - 1)
    instruments = [
        Phase3A2Instrument(
            instrument_id="I0",
            split=split,
            thermal=base_thermal,
            coupling_matrix_nm_per_K=base_coupling.copy(),
            hidden_perturbed=False,
            is_baseline=True,
            metadata={
                "source": "preserved_phase2_primary_synthetic_instrument",
                "split": split,
                "hidden_perturbed": False,
            },
        )
    ]
    for index in range(1, n_variants + 1):
        seed = stable_seed(seed_base, "phase3a2_instrument", split, index)
        rng = np.random.default_rng(int(seed))
        thermal_scale = float(rng.uniform(float(thermal_range[0]), float(thermal_range[1])))
        coupling_scale = float(rng.uniform(float(coupling_range[0]), float(coupling_range[1])))
        thermal = replace(
            base_thermal,
            tau_holder_s=tuple(float(v) * thermal_scale for v in base_thermal.tau_holder_s),
            tau_frame_s=float(base_thermal.tau_frame_s) * thermal_scale,
            tau_scanner_s=float(base_thermal.tau_scanner_s) * thermal_scale,
        )
        coupling = base_coupling * coupling_scale
        instruments.append(
            Phase3A2Instrument(
                instrument_id=f"{split[:3].upper()}_V{index}",
                split=split,
                thermal=thermal,
                coupling_matrix_nm_per_K=coupling,
                hidden_perturbed=False,
                is_baseline=False,
                metadata={
                    "source": "independent_perturbation_of_I0",
                    "split": split,
                    "thermal_scale": thermal_scale,
                    "coupling_scale": coupling_scale,
                    "seed": int(seed),
                    "hidden_perturbed": False,
                },
            )
        )
    return instruments


def f_profile(
    config: Phase3A2Config,
    *,
    category: str,
    level_name: str,
    times_s: np.ndarray,
    subcategory: str = "",
    offset_1_per_K: float = 0.0,
) -> np.ndarray:
    """Return the declared interaction-strength profile f(t)."""

    times = np.asarray(times_s, dtype=float)
    level = float(config.mismatch_levels[level_name])
    stability = config.stability
    if category == "stable":
        f = np.full_like(times, level)
    elif category == "run_to_run":
        f = np.full_like(times, max(0.0, level + float(offset_1_per_K)))
    elif category == "slow":
        delta = float(stability.get("slow_delta_1_per_K", 0.0025))
        center = float(stability.get("slow_center_s", 480.0))
        width = float(stability.get("slow_width_s", 120.0))
        s = 0.5 * (1.0 + np.tanh((times - center) / max(width, 1.0e-9)))
        f = level + delta * s
    elif category == "abrupt":
        delta = float(stability.get("abrupt_delta_1_per_K", 0.0025))
        if subcategory == "pre":
            step = float(config.t0_s) - float(stability.get("abrupt_pre_step_lead_s", 480.0))
        elif subcategory == "post":
            step = float(config.t0_s) + float(stability.get("abrupt_post_step_delay_s", 120.0))
        else:
            raise ValueError("abrupt runs require subcategory 'pre' or 'post'")
        transition = max(float(stability.get("abrupt_transition_s", 1.0)), 1.0e-9)
        s = 0.5 * (1.0 + np.tanh((times - step) / transition))
        f = level + delta * s
    else:
        raise ValueError(f"Unsupported stability category {category!r}")
    low, high = config.allowed_strength_range_1_per_K
    return np.clip(f, float(low), float(high))


def _truth_from_base_reference(
    base: GroundTruthRun,
    reference: GroundTruthRun,
    *,
    f: np.ndarray,
    category: str,
    level_name: str,
    subcategory: str,
    instrument: Phase3A2Instrument,
    protocol_name: str,
    config: Phase3A2Config,
) -> GroundTruthRun:
    times = np.asarray(base.time_s, dtype=float)
    f_arr = np.asarray(f, dtype=float)
    if f_arr.shape != times.shape:
        raise ValueError("Strength profile must align with the truth time grid")
    nominal = float(config.nominal_strength_1_per_K)
    # The Phase 2 extension stores theta_interaction = theta_holder_mean * theta
    # and places the factor itself in the second coupling block.  The
    # interaction per unit f is therefore theta_interaction @ B, not /f_nom.
    interaction_theta = np.asarray(reference.theta[:, 5:], dtype=float)
    coupling = np.asarray(instrument.coupling_matrix_nm_per_K, dtype=float)
    interaction_disp = interaction_theta @ coupling.T
    interaction_velocity = (
        np.asarray(reference.velocity_nm_s, dtype=float)
        - np.asarray(base.velocity_nm_s, dtype=float)
    ) / nominal
    f_prime = np.gradient(f_arr, times, edge_order=1)
    drift = np.asarray(base.drift_nm, dtype=float) + f_arr[:, None] * interaction_disp
    velocity = (
        np.asarray(base.velocity_nm_s, dtype=float)
        + f_arr[:, None] * interaction_velocity
        + f_prime[:, None] * interaction_disp
    )
    theta = np.column_stack([np.asarray(base.theta, dtype=float), f_arr[:, None] * interaction_theta])
    coupling_10 = np.column_stack([coupling, coupling])
    # Verify that the reconstructed feature/coupling form equals the drift.
    reconstructed = theta @ coupling_10.T
    if not np.allclose(reconstructed, drift, rtol=0.0, atol=1.0e-8):
        raise RuntimeError("Time-varying strength truth reconstruction failed")
    metadata = dict(base.metadata)
    metadata.update(
        {
            "phase3a2_category": category,
            "phase3a2_subcategory": subcategory,
            "phase3a2_level": level_name,
            "phase3a2_f_min": float(np.min(f_arr)),
            "phase3a2_f_max": float(np.max(f_arr)),
            "phase3a2_f_start": float(f_arr[0]),
            "phase3a2_f_end": float(f_arr[-1]),
            "phase3a2_f_at_origin": float(
                f_arr[int(np.argmin(np.abs(times - config.t0_s)))]
            ),
            "phase3a2_instrument_split": instrument.split,
            "phase3a2_instrument_baseline": bool(instrument.is_baseline),
            "phase3a2_hidden_perturbed": bool(instrument.hidden_perturbed),
        }
    )
    return GroundTruthRun(
        time_s=times.copy(),
        stage_temperature_C=np.asarray(base.stage_temperature_C, dtype=float).copy(),
        sensor_true_C=np.asarray(base.sensor_true_C, dtype=float).copy(),
        drift_nm=drift,
        velocity_nm_s=velocity,
        theta=theta,
        feature_names=reference.feature_names,
        coupling_matrix=coupling_10,
        thermal_config=instrument.thermal,
        instrument_id=instrument.instrument_id,
        protocol_name=protocol_name,
        category=f"phase3a2_{category}",
        hidden_states_C=(
            None if base.hidden_states_C is None else np.asarray(base.hidden_states_C, dtype=float).copy()
        ),
        extra_state_values=base.extra_state_values,
        metadata=metadata,
    )


def _base_reference_truth(
    program: Any,
    instrument: Phase3A2Instrument,
    config: Phase3A2Config,
) -> tuple[GroundTruthRun, GroundTruthRun]:
    base = simulate_nominal_truth(
        program,
        instrument.thermal,
        instrument.coupling_matrix_nm_per_K,
        instrument_id=instrument.instrument_id,
    )
    reference = simulate_temperature_coupling_truth(
        program,
        instrument.thermal,
        instrument.coupling_matrix_nm_per_K,
        strength_1_per_K=float(config.nominal_strength_1_per_K),
        instrument_id=instrument.instrument_id,
    )
    return base, reference


def make_phase3a2_truth(
    program: Any,
    instrument: Phase3A2Instrument,
    config: Phase3A2Config,
    *,
    category: str,
    level_name: str,
    subcategory: str = "",
    offset_1_per_K: float = 0.0,
    base: GroundTruthRun | None = None,
    reference: GroundTruthRun | None = None,
) -> GroundTruthRun:
    if base is None or reference is None:
        base, reference = _base_reference_truth(program, instrument, config)
    times = np.asarray(base.time_s, dtype=float)
    f = f_profile(
        config,
        category=category,
        level_name=level_name,
        times_s=times,
        subcategory=subcategory,
        offset_1_per_K=offset_1_per_K,
    )
    return _truth_from_base_reference(
        base,
        reference,
        f=f,
        category=category,
        level_name=level_name,
        subcategory=subcategory,
        instrument=instrument,
        protocol_name=str(program.name),
        config=config,
    )


def _group_seeds(
    config: Phase3A2Config,
    *,
    split: str,
    group_index: int,
) -> dict[str, int]:
    base = int(config.development_seed if split == "development" else config.evaluation_seed)
    return {
        "temperature": int(stable_seed(base, "phase3a2", split, group_index, "temperature")),
        "sample": int(stable_seed(base, "phase3a2", split, group_index, "sample")),
        "reference": int(stable_seed(base, "phase3a2", split, group_index, "reference")),
    }


def phase3a2_group_assignments(
    config: Phase3A2Config,
    *,
    split: str,
    instruments: Sequence[Phase3A2Instrument],
    n_groups: int,
) -> list[dict[str, Any]]:
    """Pre-assign independent groups without generating their latent truths."""

    if split not in {"development", "evaluation"}:
        raise ValueError("split must be 'development' or 'evaluation'")
    protocols_list = list(config.protocols)
    rows: list[dict[str, Any]] = []
    for g in range(int(n_groups)):
        if split == "development":
            instrument = instruments[g % len(instruments)]
            protocol_name = protocols_list[g % len(protocols_list)]
        else:
            instrument = instruments[(g // len(protocols_list)) % len(instruments)]
            protocol_name = protocols_list[g % len(protocols_list)]
        seeds = _group_seeds(config, split=split, group_index=g)
        rows.append(
            {
                "group_id": f"a2_{split}|G{g:03d}|{instrument.instrument_id}|{protocol_name}",
                "split": split,
                "group_index": int(g),
                "instrument_id": instrument.instrument_id,
                "instrument_is_baseline": bool(instrument.is_baseline),
                "instrument_hidden_perturbed": bool(instrument.hidden_perturbed),
                "protocol_name": protocol_name,
                "temperature_seed": int(seeds["temperature"]),
                "sample_seed": int(seeds["sample"]),
                "reference_seed": int(seeds["reference"]),
            }
        )
    return rows


def build_phase3a2_groups(
    project_root: str | Path,
    config: Phase3A2Config,
    *,
    split: str,
    instruments: Sequence[Phase3A2Instrument],
    protocols: Mapping[str, Any],
    n_groups: int,
) -> list[Phase3A2RunSpec]:
    if split not in {"development", "evaluation"}:
        raise ValueError("split must be 'development' or 'evaluation'")
    if not instruments:
        raise ValueError("At least one instrument is required")
    protocols_list = list(config.protocols)
    runs: list[Phase3A2RunSpec] = []
    for g in range(int(n_groups)):
        if split == "development":
            instrument = instruments[g % len(instruments)]
            protocol_name = protocols_list[g % len(protocols_list)]
        else:
            instrument = instruments[(g // len(protocols_list)) % len(instruments)]
            protocol_name = protocols_list[g % len(protocols_list)]
        program = protocols[protocol_name]
        base, reference = _base_reference_truth(program, instrument, config)
        seeds = _group_seeds(config, split=split, group_index=g)
        group_id = f"a2_{split}|G{g:03d}|{instrument.instrument_id}|{protocol_name}"
        for level_name, level_value in config.mismatch_levels.items():
            prior_key = f"{instrument.instrument_id}|{level_name}"
            # Stable run.
            truth = _truth_from_base_reference(
                base,
                reference,
                f=f_profile(
                    config,
                    category="stable",
                    level_name=level_name,
                    times_s=np.asarray(base.time_s, dtype=float),
                ),
                category="stable",
                level_name=level_name,
                subcategory="",
                instrument=instrument,
                protocol_name=protocol_name,
                config=config,
            )
            runs.append(
                Phase3A2RunSpec(
                    group_id=group_id,
                    run_id=f"{group_id}|stable|-|{level_name}|one",
                    instrument_id=instrument.instrument_id,
                    protocol_name=protocol_name,
                    split=split,
                    category="stable",
                    subcategory="",
                    level_name=level_name,
                    f_level_1_per_K=float(level_value),
                    f_run_offset_1_per_K=0.0,
                    truth=truth,
                    seeds=seeds,
                    prior_key=prior_key,
                    metadata={
                        "instrument_split": split,
                        "instrument_is_baseline": bool(instrument.is_baseline),
                        "hidden_perturbed": bool(instrument.hidden_perturbed),
                    },
                )
            )
            # Run-to-run strength variation.
            offsets = list(config.stability.get("run_to_run_offsets_1_per_K", [-0.0025, 0.0, 0.0025]))
            for offset_index, offset in enumerate(offsets):
                run_truth = make_phase3a2_truth(
                    program,
                    instrument,
                    config,
                    category="run_to_run",
                    level_name=level_name,
                    offset_1_per_K=float(offset),
                    base=base,
                    reference=reference,
                )
                runs.append(
                    Phase3A2RunSpec(
                        group_id=group_id,
                        run_id=f"{group_id}|run_to_run|-|{level_name}|o{offset_index}",
                        instrument_id=instrument.instrument_id,
                        protocol_name=protocol_name,
                        split=split,
                        category="run_to_run",
                        subcategory="",
                        level_name=level_name,
                        f_level_1_per_K=float(level_value),
                        f_run_offset_1_per_K=float(offset),
                        truth=run_truth,
                        seeds=seeds,
                        prior_key=prior_key,
                        metadata={
                            "instrument_split": split,
                            "instrument_is_baseline": bool(instrument.is_baseline),
                            "hidden_perturbed": bool(instrument.hidden_perturbed),
                        },
                    )
                )
            # Slow within-run variation.
            slow_truth = make_phase3a2_truth(
                program,
                instrument,
                config,
                category="slow",
                level_name=level_name,
                base=base,
                reference=reference,
            )
            runs.append(
                Phase3A2RunSpec(
                    group_id=group_id,
                    run_id=f"{group_id}|slow|-|{level_name}|one",
                    instrument_id=instrument.instrument_id,
                    protocol_name=protocol_name,
                    split=split,
                    category="slow",
                    subcategory="",
                    level_name=level_name,
                    f_level_1_per_K=float(level_value),
                    f_run_offset_1_per_K=0.0,
                    truth=slow_truth,
                    seeds=seeds,
                    prior_key=prior_key,
                    metadata={
                        "instrument_split": split,
                        "instrument_is_baseline": bool(instrument.is_baseline),
                        "hidden_perturbed": bool(instrument.hidden_perturbed),
                    },
                )
            )
            # Abrupt pre-scan and post-scan steps.
            leads = {
                "pre": float(config.stability.get("abrupt_pre_step_lead_s", 480.0)),
                "post": -float(config.stability.get("abrupt_post_step_delay_s", 120.0)),
            }
            for subcategory, _ in leads.items():
                abrupt_truth = make_phase3a2_truth(
                    program,
                    instrument,
                    config,
                    category="abrupt",
                    level_name=level_name,
                    subcategory=subcategory,
                    base=base,
                    reference=reference,
                )
                runs.append(
                    Phase3A2RunSpec(
                        group_id=group_id,
                        run_id=f"{group_id}|abrupt|{subcategory}|{level_name}|one",
                        instrument_id=instrument.instrument_id,
                        protocol_name=protocol_name,
                        split=split,
                        category="abrupt",
                        subcategory=subcategory,
                        level_name=level_name,
                        f_level_1_per_K=float(level_value),
                        f_run_offset_1_per_K=0.0,
                        truth=abrupt_truth,
                        seeds=seeds,
                        prior_key=prior_key,
                        metadata={
                            "instrument_split": split,
                            "instrument_is_baseline": bool(instrument.is_baseline),
                            "hidden_perturbed": bool(instrument.hidden_perturbed),
                        },
                    )
                )
    return runs


def build_phase3a2_prior_specs(
    config: Phase3A2Config,
    *,
    split: str,
    instruments: Sequence[Phase3A2Instrument],
    protocols: Mapping[str, Any],
    seed_namespace: str = "prior",
) -> list[Phase3A2PriorSpec]:
    """Build completed prior calibration runs disjoint from all evaluation groups."""

    prior_cfg = config.prior_calibration
    protocol_names = [str(v) for v in prior_cfg.get("protocols", config.protocols)]
    n_replicates = int(prior_cfg.get("n_replicates", 4))
    base_seed = int(config.random_seed)
    specs: list[Phase3A2PriorSpec] = []
    for instrument in instruments:
        for level_name, level_value in config.mismatch_levels.items():
            for replicate in range(n_replicates):
                protocol_name = protocol_names[replicate % len(protocol_names)]
                program = protocols[protocol_name]
                truth = make_phase3a2_truth(
                    program,
                    instrument,
                    config,
                    category="stable",
                    level_name=level_name,
                )
                seed = int(
                    stable_seed(
                        base_seed,
                        "phase3a2",
                        seed_namespace,
                        split,
                        instrument.instrument_id,
                        level_name,
                        replicate,
                    )
                )
                # Separate noise streams for the completed calibration run.
                sample_seed = int(stable_seed(seed, "sample"))
                reference_seed = int(stable_seed(seed, "reference"))
                temperature_seed = int(stable_seed(seed, "temperature"))
                prior_key = f"{instrument.instrument_id}|{level_name}"
                specs.append(
                    Phase3A2PriorSpec(
                        prior_key=prior_key,
                        instrument_id=instrument.instrument_id,
                        split=split,
                        level_name=level_name,
                        f_level_1_per_K=float(level_value),
                        protocol_name=protocol_name,
                        replicate=replicate,
                        truth=truth,
                        seeds={
                            "temperature": temperature_seed,
                            "sample": sample_seed,
                            "reference": reference_seed,
                        },
                        run_id=f"prior|{split}|{instrument.instrument_id}|{level_name}|{protocol_name}|r{replicate}",
                        measurement_name=config.prior_measurement.name,
                    )
                )
    return specs
