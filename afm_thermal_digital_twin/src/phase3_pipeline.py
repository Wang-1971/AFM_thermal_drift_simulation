"""Phase 3A orchestration: causal synthetic forecasting pilot.

The pilot is deliberately fixed-origin.  One forecast is issued at the start of
the scan, with zero predicted increment at the origin.  Every model, information
set, and paired group is evaluated on the same development runs.  The final
Phase 3 confirmation protocols are defined and hashed before fitting but are
never simulated or scored here.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .configuration import load_instrument_configs, load_scan_config
from .drift_model import DriftModelConfig, compute_drift
from .export import write_json
from .observation_model import frame_average_timeseries
from .phase3_config import (
    Phase3AConfig,
    canonical_json_hash,
    config_as_dict,
    file_sha256,
    load_phase3_config,
    load_sealed_protocol_payload,
)
from .phase3_forecast import (
    HolderFilterResult,
    ObserverFit,
    PhysicalModel,
    condition_holders_with_kalman_filter,
    constant_velocity_increment,
    fit_hidden_mode_observer,
    fit_temperature_coupling_model,
    interpolate_theta,
    load_phase2_frozen_models,
    model_for_i0,
    nominal_physical_model,
    observer_future_correction,
    observer_prior_sensitivity,
    physical_absolute,
    physical_increment,
    simulate_thermal_grid,
    theta_base,
    theta_with_conditioned_holders,
)
from .phase3_simulation import (
    Phase3Instruments,
    Phase3LatentRun,
    TemperatureHistory,
    XYHistory,
    build_phase3_instruments,
    calibration_run_specs,
    dense_xy_history,
    filter_xy_history,
    load_phase3_protocols,
    paired_frame_perturbation,
    phase3_scan_config,
    protocol_cycle,
    sealed_design_manifest,
    simulate_nominal_truth,
    simulate_temperature_coupling_truth,
    sparse_frame_xy_history,
    stable_seed,
    temperature_history,
    theoretical_paired_x_separation,
)
from .raster_scan import simulate_raster_scan
from .reference_surface import build_synthetic_reference_surface
from .state_space import simulate_thermal_state_space


SCENARIO_MATCHED = "matched"
SCENARIO_TEMPERATURE = "temperature_coupling"
SCENARIO_PAIRED_NOMINAL = "paired_hidden_nominal"
SCENARIO_PAIRED_I0 = "paired_hidden_i0"
SCENARIO_TRANSFER = "transfer"


@dataclass
class EvalRunSpec:
    """One evaluation run and its group metadata."""

    group_id: str
    run_id: str
    scenario: str
    member: str
    protocol_name: str
    strength_name: str
    strength_value: float
    instrument_id: str
    noise_scale: float
    truth: Any
    seeds: dict[str, int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ThermalContext:
    """Base and temperature-conditioned thermal trajectories for one run."""

    thermal_key: tuple[Any, ...]
    base_result: Any
    base_theta: np.ndarray
    theta_u_pixel: np.ndarray
    theta_u_horizon: np.ndarray
    theta_u_t0: np.ndarray
    base_holder_t0: np.ndarray
    filter_result: HolderFilterResult | None = None
    theta_t_grid: np.ndarray | None = None
    theta_t_pixel: np.ndarray | None = None
    theta_t_horizon: np.ndarray | None = None
    theta_t_t0: np.ndarray | None = None
    past_time_s: np.ndarray | None = None
    theta_t_past: np.ndarray | None = None


def _thermal_key(config: Any) -> tuple[Any, ...]:
    return (
        tuple(float(v) for v in config.tau_holder_s),
        float(config.tau_frame_s),
        float(config.tau_scanner_s),
        float(config.frame_gain),
        float(config.scanner_gain),
        float(config.ambient_temperature_C),
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _holder_feature_correction(
    delta_holder_C: np.ndarray,
    taus_s: np.ndarray,
    query_times_s: np.ndarray,
    decision_time_s: float,
) -> np.ndarray:
    """Feature correction corresponding to a holder-state error at t0."""

    query = np.asarray(query_times_s, dtype=float)
    delta = np.asarray(delta_holder_C, dtype=float)
    taus = np.asarray(taus_s, dtype=float)
    if delta.shape != (4,) or taus.shape != (4,):
        raise ValueError("delta_holder_C and taus_s must have four entries")
    if np.any(query < float(decision_time_s) - 1.0e-9):
        raise ValueError("holder state correction is defined for the forecast future")
    decay = np.exp(
        -np.maximum(query - float(decision_time_s), 0.0)[:, None] / taus[None, :]
    )
    d = delta[None, :] * decay
    mean = d.mean(axis=1)
    ew = (d[:, 1] + d[:, 3] - d[:, 0] - d[:, 2]) / 2.0
    ns = (d[:, 0] + d[:, 1] - d[:, 2] - d[:, 3]) / 2.0
    return np.column_stack([mean, ew, ns, np.zeros(query.size), np.zeros(query.size)])


class Phase3ARunner:
    """Execute and persist the Phase 3A pilot."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        mode: str = "pilot",
        stage: str = "3a",
    ) -> None:
        if stage != "3a":
            raise ValueError("This checkpoint is restricted to Stage 3A")
        self.project_root = Path(project_root).resolve()
        self.config = load_phase3_config(self.project_root / "configs" / "phase3.yaml")
        self.mode_name = str(mode)
        self.mode = self.config.mode(self.mode_name)
        self.results_dir = self.project_root / "results" / "phase3" / "3a"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        (self.results_dir / "figures").mkdir(exist_ok=True)
        (self.results_dir / "audit").mkdir(exist_ok=True)
        (self.results_dir / "verification").mkdir(exist_ok=True)
        self.protocols = load_phase3_protocols(self.project_root)
        self.instrument_nominal = load_instrument_configs(
            self.project_root / "configs" / "instrument.yaml"
        )
        self.scan_config = phase3_scan_config(
            self.project_root, self.config.t0_s, self.config.frame_time_s
        )
        self.surface = build_synthetic_reference_surface(
            self.instrument_nominal.reference_surface
        )
        self.transfer_seed = stable_seed(
            self.config.random_seed, "phase3", "transfer_instruments"
        )
        self.instruments: Phase3Instruments = build_phase3_instruments(
            self.project_root,
            transfer_instruments=self.config.transfer_instruments,
            transfer_seed=self.transfer_seed,
        )
        self.i0 = self.instruments.phase2_primary
        self.models = load_phase2_frozen_models(self.project_root)
        self.nominal_model = replace(
            nominal_physical_model(self.instrument_nominal), name="NominalControl"
        )
        self.i0_control = replace(
            model_for_i0(self.i0), name="I0Control"
        )
        self.calibration_models: dict[str, PhysicalModel] = {}
        self.calibration_records: list[dict[str, Any]] = []
        self.context_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.pixel_acquisition_time_s: np.ndarray | None = None
        self.surface_image_shape: tuple[int, int] | None = None
        self.run_specs: list[EvalRunSpec] = []
        self.prior_sensitivity_rows: list[dict[str, Any]] = []
        self._start_time = time.perf_counter()
        self._start_unix_s = time.time()

    # ------------------------------------------------------------------
    # Configuration and cached thermal base trajectories
    # ------------------------------------------------------------------
    @property
    def horizons_s(self) -> np.ndarray:
        return np.asarray(self.config.horizons_s, dtype=float)

    @property
    def horizon_times_s(self) -> np.ndarray:
        return float(self.config.t0_s) + self.horizons_s

    def _pixel_times(self) -> np.ndarray:
        if self.pixel_acquisition_time_s is not None:
            return self.pixel_acquisition_time_s
        # The acquisition timestamps depend only on the scan configuration and
        # absolute start time.  Use the preserved raster engine once.
        program = self.protocols["P4"]
        truth = simulate_nominal_truth(
            program,
            self.i0.thermal,
            self.i0.coupling_matrix_nm_per_K,
            instrument_id="I0",
        )
        scan = simulate_raster_scan(
            truth.drift_trajectory(), self.surface, self.scan_config, program
        )
        self.pixel_acquisition_time_s = scan.acquisition_time_s.reshape(-1)
        self.surface_image_shape = scan.acquisition_time_s.shape
        return self.pixel_acquisition_time_s

    def _base_thermal(self, protocol_name: str, thermal_config: Any) -> tuple[Any, np.ndarray]:
        key = (protocol_name, _thermal_key(thermal_config), self.config.t0_s, self.config.frame_time_s)
        cached = self.context_cache.get(key)
        if cached is not None:
            return cached["result"], cached["theta"]
        program = self.protocols[protocol_name]
        result = simulate_thermal_grid(
            program, thermal_config, end_time_s=self.config.t0_s + self.config.frame_time_s
        )
        theta = theta_base(result)
        self.context_cache[key] = {"result": result, "theta": theta}
        return result, theta

    def _u_context(self, protocol_name: str, thermal_config: Any) -> dict[str, Any]:
        key = (protocol_name, _thermal_key(thermal_config), "U", self.config.t0_s, self.config.frame_time_s)
        cached = self.context_cache.get(key)
        if cached is not None:
            return cached
        result, theta = self._base_thermal(protocol_name, thermal_config)
        pixel_times = self._pixel_times()
        theta_pixel = interpolate_theta(theta, result.time_s, pixel_times)
        theta_t0 = interpolate_theta(
            theta, result.time_s, np.asarray([self.config.t0_s], dtype=float)
        )[0]
        theta_horizon = interpolate_theta(theta, result.time_s, self.horizon_times_s)
        holder_t0 = np.asarray(result.temperatures_C[:, :4], dtype=float)[
            int(np.argmin(np.abs(result.time_s - self.config.t0_s)))
        ] - float(thermal_config.ambient_temperature_C)
        payload = {
            "result": result,
            "theta": theta,
            "theta_pixel": theta_pixel,
            "theta_horizon": theta_horizon,
            "theta_t0": theta_t0,
            "base_holder_t0": holder_t0,
        }
        self.context_cache[key] = payload
        return payload

    def _t_context(self, protocol_name: str, thermal_config: Any, temperature: TemperatureHistory) -> dict[str, Any]:
        key = (protocol_name, _thermal_key(thermal_config), "T", self.config.t0_s, self.config.frame_time_s)
        cached = self.context_cache.get(key)
        if cached is not None:
            return cached
        base = self._u_context(protocol_name, thermal_config)
        result = base["result"]
        holder_filter = condition_holders_with_kalman_filter(
            result,
            temperature_history=temperature,
            decision_time_s=self.config.t0_s,
            prior_std_C=self.config.holder_kf_prior_std_C,
            process_noise_std_C=self.config.holder_kf_process_noise_C,
            temperature_latency_s=self.config.temperature_latency_s,
        )
        theta_t_grid = theta_with_conditioned_holders(
            result, holder_filter, decision_time_s=self.config.t0_s
        )
        past_mask = np.asarray(result.time_s, dtype=float) <= self.config.t0_s + 1.0e-9
        past_time = np.asarray(result.time_s, dtype=float)[past_mask]
        theta_t_past = theta_t_grid[past_mask]
        if holder_filter.fallback:
            delta0 = np.zeros(4, dtype=float)
        else:
            delta0 = (
                holder_filter.holder_excursion_C[-1] - base["base_holder_t0"]
            )
        taus = np.asarray(thermal_config.tau_holder_s, dtype=float)
        pixel_times = self._pixel_times()
        correction_pixel = _holder_feature_correction(
            delta0, taus, pixel_times, self.config.t0_s
        )
        correction_horizon = _holder_feature_correction(
            delta0, taus, self.horizon_times_s, self.config.t0_s
        )
        correction_t0 = _holder_feature_correction(
            delta0, taus, np.asarray([self.config.t0_s], dtype=float), self.config.t0_s
        )
        payload = {
            **base,
            "filter_result": holder_filter,
            "theta_t_grid": theta_t_grid,
            "past_time_s": past_time,
            "theta_t_past": theta_t_past,
            "theta_t_pixel": base["theta_pixel"] + correction_pixel,
            "theta_t_horizon": base["theta_horizon"] + correction_horizon,
            "theta_t_t0": base["theta_t0"] + correction_t0[0],
        }
        self.context_cache[key] = payload
        return payload

    # ------------------------------------------------------------------
    # Offline calibration of the temperature-interaction extension
    # ------------------------------------------------------------------
    def _calibration_histories(
        self,
        *,
        strength_1_per_K: float,
        label: str,
    ) -> tuple[dict[str, list[XYHistory]], list[dict[str, Any]]]:
        histories: dict[str, list[XYHistory]] = {}
        records: list[dict[str, Any]] = []
        for spec in calibration_run_specs(self.config, strength_1_per_K=strength_1_per_K):
            protocol_name = str(spec["protocol_name"])
            program = self.protocols[protocol_name]
            if abs(strength_1_per_K) <= 0.0:
                truth = simulate_nominal_truth(
                    program,
                    self.i0.thermal,
                    self.i0.coupling_matrix_nm_per_K,
                    instrument_id="I0",
                )
            else:
                truth = simulate_temperature_coupling_truth(
                    program,
                    self.i0.thermal,
                    self.i0.coupling_matrix_nm_per_K,
                    strength_1_per_K=strength_1_per_K,
                    instrument_id="I0",
                )
            history = dense_xy_history(
                truth,
                end_time_s=float(program.total_duration_s),
                latency_s=0.0,
                sigma_nm=self.config.xy_noise_std_nm,
                random_seed=int(spec["seed"]),
                noise_scale=1.0,
            )
            histories.setdefault(protocol_name, []).append(history)
            records.append(
                {
                    "label": label,
                    "group": label,
                    "protocol": protocol_name,
                    "replicate": int(spec["replicate"]),
                    "calibration_strength_1_per_K": float(strength_1_per_K),
                    "random_seed": int(spec["seed"]),
                    "n_observations": history.n_observations,
                    "duration_s": float(program.total_duration_s),
                }
            )
        return histories, records

    def _fit_calibration_models(self) -> None:
        cold = self._calibration_histories(
            strength_1_per_K=self.config.matched_temperature_coupling_1_per_K,
            label="matched",
        )
        matched_histories, matched_records = cold
        self.calibration_models["matched"] = fit_temperature_coupling_model(
            calibration_histories=matched_histories,
            protocols=self.protocols,
            thermal_config=self.models["M3"].thermal_config,
            name="TCpl_matched",
            alphas=self.config.temperature_ridge_alphas,
        )
        self.calibration_records.extend(matched_records)

        calibration_strength = dict(self.config.temperature_coupling_groups_1_per_K)[
            self.config.temperature_calibration_group
        ]
        warm = self._calibration_histories(
            strength_1_per_K=float(calibration_strength),
            label="nominal",
        )
        nominal_histories, nominal_records = warm
        self.calibration_models["nominal"] = fit_temperature_coupling_model(
            calibration_histories=nominal_histories,
            protocols=self.protocols,
            thermal_config=self.models["M3"].thermal_config,
            name="TCpl_nominal",
            alphas=self.config.temperature_ridge_alphas,
        )
        self.calibration_records.extend(nominal_records)

    # ------------------------------------------------------------------
    # Evaluation groups and runs
    # ------------------------------------------------------------------
    def _seeds_for_group(self, scenario: str, group_index: int, group_id: str) -> dict[str, int]:
        return {
            "temperature": stable_seed(
                self.config.random_seed, "eval", scenario, group_index, "temperature"
            ),
            "dense": stable_seed(
                self.config.random_seed, "eval", scenario, group_index, "xy_dense"
            ),
            "sparse": stable_seed(
                self.config.random_seed, "eval", scenario, group_index, "xy_sparse"
            ),
        }

    def _build_eval_runs(self) -> list[EvalRunSpec]:
        runs: list[EvalRunSpec] = []
        # Matched-model control.
        for g in range(self.mode.n_groups):
            protocol_name = protocol_cycle(
                self.config.development_protocol_cycle, g
            )
            group_id = f"matched|G{g:03d}"
            seeds = self._seeds_for_group(SCENARIO_MATCHED, g, group_id)
            truth = simulate_nominal_truth(
                self.protocols[protocol_name],
                self.i0.thermal,
                self.i0.coupling_matrix_nm_per_K,
                instrument_id="I0",
            )
            runs.append(
                EvalRunSpec(
                    group_id=group_id,
                    run_id=f"{group_id}|I0",
                    scenario=SCENARIO_MATCHED,
                    member="run",
                    protocol_name=protocol_name,
                    strength_name="matched",
                    strength_value=0.0,
                    instrument_id="I0",
                    noise_scale=1.0,
                    truth=truth,
                    seeds=seeds,
                )
            )
        # Temperature-dependent coupling, sampled in blocks.  The strength
        # label is used ONLY for evaluation stratification; no model selection
        # or feature construction reads it.
        for g in range(self.mode.n_groups):
            protocol_name = protocol_cycle(
                self.config.development_protocol_cycle, g
            )
            group_id = f"temperature_coupling|G{g:03d}"
            seeds = self._seeds_for_group(SCENARIO_TEMPERATURE, g, group_id)
            for strength_name, strength_value in self.config.temperature_coupling_groups_1_per_K:
                truth = simulate_temperature_coupling_truth(
                    self.protocols[protocol_name],
                    self.i0.thermal,
                    self.i0.coupling_matrix_nm_per_K,
                    strength_1_per_K=float(strength_value),
                    instrument_id="I0",
                )
                runs.append(
                    EvalRunSpec(
                        group_id=group_id,
                        run_id=f"{group_id}|{strength_name}",
                        scenario=SCENARIO_TEMPERATURE,
                        member=strength_name,
                        protocol_name=protocol_name,
                        strength_name=strength_name,
                        strength_value=float(strength_value),
                        instrument_id="I0",
                        noise_scale=1.0,
                        truth=truth,
                        seeds=seeds,
                    )
                )
        # Paired hidden-frame perturbation, nominal Phase 1 analytical control.
        for g in range(self.mode.n_groups):
            protocol_name = self.config.paired_protocol
            group_id = f"paired_hidden_nominal|G{g:03d}"
            seeds = self._seeds_for_group(SCENARIO_PAIRED_NOMINAL, g, group_id)
            noise_scale = float(
                self.config.paired_noise_scales[g % len(self.config.paired_noise_scales)]
            )
            base = simulate_nominal_truth(
                self.protocols[protocol_name],
                self.instrument_nominal.thermal,
                self.instrument_nominal.thermo_mechanical.matrix,
                instrument_id="nominal",
            )
            for sign, member in ((1.0, "plus"), (-1.0, "minus")):
                truth = paired_frame_perturbation(
                    base,
                    t0_s=self.config.t0_s,
                    L_s=self.config.paired_L_s,
                    a_K=self.config.paired_a_K,
                    sign=sign,
                )
                runs.append(
                    EvalRunSpec(
                        group_id=group_id,
                        run_id=f"{group_id}|{member}",
                        scenario=SCENARIO_PAIRED_NOMINAL,
                        member=member,
                        protocol_name=protocol_name,
                        strength_name="paired",
                        strength_value=0.0,
                        instrument_id="nominal",
                        noise_scale=noise_scale,
                        truth=truth,
                        seeds=seeds,
                        metadata={"sign": sign},
                    )
                )
        # Secondary paired control with the Phase 2 primary instrument.
        if self.config.paired_secondary_instrument:
            for g in range(self.mode.n_groups):
                protocol_name = self.config.paired_protocol
                group_id = f"paired_hidden_i0|G{g:03d}"
                seeds = self._seeds_for_group(SCENARIO_PAIRED_I0, g, group_id)
                noise_scale = float(
                    self.config.paired_noise_scales[g % len(self.config.paired_noise_scales)]
                )
                base = simulate_nominal_truth(
                    self.protocols[protocol_name],
                    self.i0.thermal,
                    self.i0.coupling_matrix_nm_per_K,
                    instrument_id="I0",
                )
                for sign, member in ((1.0, "plus"), (-1.0, "minus")):
                    truth = paired_frame_perturbation(
                        base,
                        t0_s=self.config.t0_s,
                        L_s=self.config.paired_L_s,
                        a_K=self.config.paired_a_K,
                        sign=sign,
                    )
                    runs.append(
                        EvalRunSpec(
                            group_id=group_id,
                            run_id=f"{group_id}|{member}",
                            scenario=SCENARIO_PAIRED_I0,
                            member=member,
                            protocol_name=protocol_name,
                            strength_name="paired",
                            strength_value=0.0,
                            instrument_id="I0",
                            noise_scale=noise_scale,
                            truth=truth,
                            seeds=seeds,
                            metadata={"sign": sign},
                        )
                    )
        # Zero-shot transfer to instruments never used in training, with no
        # recalibration budget.  Instruments are paired within each group.
        for g in range(self.mode.n_transfer_groups):
            protocol_name = self.config.transfer_protocol
            group_id = f"transfer|G{g:03d}"
            seeds = self._seeds_for_group(SCENARIO_TRANSFER, g, group_id)
            for instrument_id in self.config.transfer_instruments:
                instrument = self.instruments.transfer[instrument_id]
                truth = simulate_nominal_truth(
                    self.protocols[protocol_name],
                    instrument.thermal,
                    instrument.coupling_matrix_nm_per_K,
                    instrument_id=instrument_id,
                )
                runs.append(
                    EvalRunSpec(
                        group_id=group_id,
                        run_id=f"{group_id}|{instrument_id}",
                        scenario=SCENARIO_TRANSFER,
                        member=instrument_id,
                        protocol_name=protocol_name,
                        strength_name="transfer",
                        strength_value=0.0,
                        instrument_id=instrument_id,
                        noise_scale=1.0,
                        truth=truth,
                        seeds=seeds,
                    )
                )
        self.run_specs = runs
        return runs

    # ------------------------------------------------------------------
    # Model lists for each scenario
    # ------------------------------------------------------------------
    def _model_cases(self, spec: EvalRunSpec) -> list[tuple[PhysicalModel, str, bool]]:
        """Return (model, role, analytical_control) for one evaluation run."""

        if spec.scenario == SCENARIO_MATCHED:
            return [
                (self.models["M2"], "frozen_phase2_same_instrument", False),
                (self.models["M3"], "frozen_phase2_same_instrument", False),
                (self.nominal_model, "analytical_control", True),
                (self.calibration_models["matched"], "phase3_calibrated_same_instrument", False),
            ]
        if spec.scenario == SCENARIO_TEMPERATURE:
            # The model is fixed after offline calibration at the declared
            # nominal coupling.  The strength label is never used here.
            return [
                (self.models["M2"], "frozen_phase2_same_instrument", False),
                (self.models["M3"], "frozen_phase2_same_instrument", False),
                (self.calibration_models["nominal"], "phase3_calibrated_same_instrument", False),
            ]
        if spec.scenario == SCENARIO_PAIRED_NOMINAL:
            return [
                (self.models["M2"], "zero_shot_transfer_from_I0", False),
                (self.models["M3"], "zero_shot_transfer_from_I0", False),
                (self.nominal_model, "analytical_control", True),
            ]
        if spec.scenario == SCENARIO_PAIRED_I0:
            return [
                (self.models["M2"], "frozen_phase2_same_instrument", False),
                (self.models["M3"], "frozen_phase2_same_instrument", False),
                (self.i0_control, "analytical_control", True),
            ]
        if spec.scenario == SCENARIO_TRANSFER:
            return [
                (self.models["M2"], "zero_shot_transfer_no_recalibration", False),
                (self.models["M3"], "zero_shot_transfer_no_recalibration", False),
                (
                    self.calibration_models["matched"],
                    "zero_shot_transfer_no_recalibration",
                    False,
                ),
            ]
        raise ValueError(f"Unknown scenario {spec.scenario!r}")

    # ------------------------------------------------------------------
    # Metrics and forecast construction
    # ------------------------------------------------------------------
    def _truth_scan(self, spec: EvalRunSpec) -> Any:
        return simulate_raster_scan(
            spec.truth.drift_trajectory(),
            self.surface,
            self.scan_config,
            self.protocols[spec.protocol_name],
        )

    def _truth_horizon_increment(self, spec: EvalRunSpec) -> np.ndarray:
        from .drift_model import drift_at_times

        trajectory = spec.truth.drift_trajectory()
        future = drift_at_times(trajectory, self.horizon_times_s)
        reference = drift_at_times(
            trajectory, np.asarray([self.config.t0_s], dtype=float)
        )[0]
        return future - reference[None, :]

    def _metrics(
        self,
        *,
        spec: EvalRunSpec,
        track: str,
        input_set: str,
        xy_cadence: str,
        model_name: str,
        model_role: str,
        analytical_control: bool,
        observer: bool,
        axes: tuple[str, ...],
        z_defined: bool,
        pred_pixel: np.ndarray,
        pred_horizon: np.ndarray,
        true_pixel: np.ndarray,
        true_horizon: np.ndarray,
        valid: np.ndarray,
        history_flags: Mapping[str, Any],
        observer_fit: ObserverFit | None,
        model: PhysicalModel | None,
        noise_scale: float,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if pred_pixel.shape[1] < 2 or pred_horizon.shape[1] < 2:
            raise ValueError("Every forecast must contain X and Y")
        if pred_pixel.shape[0] != true_pixel.shape[0]:
            raise ValueError("Pixel forecast and truth lengths differ")
        if pred_horizon.shape[0] != self.horizons_s.size:
            raise ValueError("Horizon forecast length differs from the configured horizons")
        valid = np.asarray(valid, dtype=bool).reshape(-1)
        if valid.shape != (true_pixel.shape[0],):
            raise ValueError("Valid mask shape differs from pixel truth")
        err = pred_pixel[:, :2] - true_pixel[:, :2]
        err_valid = err[valid]
        rmse_x = float(np.sqrt(np.mean(err_valid[:, 0] ** 2)))
        rmse_y = float(np.sqrt(np.mean(err_valid[:, 1] ** 2)))
        euclid = np.hypot(err_valid[:, 0], err_valid[:, 1])
        primary = float(np.sqrt(np.mean(np.sum(err_valid**2, axis=1))))
        endpoint_err = np.hypot(
            pred_horizon[-1, 0] - true_horizon[-1, 0],
            pred_horizon[-1, 1] - true_horizon[-1, 1],
        )
        metric: dict[str, Any] = {
            "group_id": spec.group_id,
            "run_id": spec.run_id,
            "scenario": spec.scenario,
            "protocol_name": spec.protocol_name,
            "strength_name": spec.strength_name,
            "strength_1_per_K": float(spec.strength_value),
            "member": spec.member,
            "instrument_id": spec.instrument_id,
            "noise_scale": float(noise_scale),
            "track": track,
            "input_set": input_set,
            "xy_cadence": xy_cadence,
            "model_name": model_name,
            "model_role": model_role,
            "analytical_control": bool(analytical_control),
            "observer": bool(observer),
            "z_observed": False,
            "z_predicted": bool(z_defined and "z" in axes),
            "history_available": bool(history_flags.get("history_available", False)),
            "temperature_available": bool(history_flags.get("temperature_available", False)),
            "xy_available": bool(history_flags.get("xy_available", False)),
            "n_temperature_observations": int(history_flags.get("n_temperature_observations", 0)),
            "n_xy_observations_total": int(history_flags.get("n_xy_observations_total", 0)),
            "n_xy_observations_window": int(history_flags.get("n_xy_observations_window", 0)),
            "pixel_rmse_xy_nm": primary,
            "pixel_rmse_x_nm": rmse_x,
            "pixel_rmse_y_nm": rmse_y,
            "pixel_mae_xy_nm": float(np.mean(euclid)),
            "pixel_p95_xy_nm": float(np.percentile(euclid, 95.0)),
            "endpoint_error_xy_nm": float(endpoint_err),
            "n_pixels_valid": int(np.count_nonzero(valid)),
            "valid_fraction": float(np.mean(valid)),
            "observer_fallback": bool(observer_fit.fallback) if observer_fit is not None else False,
            "observer_fallback_reason": (
                "" if observer_fit is None else observer_fit.fallback_reason
            ),
            "observer_prior_std_K": (
                float(observer_fit.prior_std_K) if observer_fit is not None else float("nan")
            ),
            "observer_n_observation_units": (
                int(observer_fit.n_observation_units) if observer_fit is not None else 0
            ),
            "observer_n_scalar_rows": (
                int(observer_fit.n_scalar_rows) if observer_fit is not None else 0
            ),
            "observer_condition_number": (
                float(observer_fit.condition_number)
                if observer_fit is not None and observer_fit.condition_number is not None
                else float("nan")
            ),
            "observer_singular_values": (
                json.dumps(observer_fit.singular_values.tolist())
                if observer_fit is not None
                else ""
            ),
            "observer_delta_frame_K": (
                float(observer_fit.delta_K[0]) if observer_fit is not None and not observer_fit.fallback else float("nan")
            ),
            "observer_delta_scanner_K": (
                float(observer_fit.delta_K[1]) if observer_fit is not None and not observer_fit.fallback else float("nan")
            ),
            "model_source": "" if model is None else model.source,
        }
        if "z" in axes and z_defined:
            z_err = pred_pixel[:, 2] - true_pixel[:, 2]
            z_valid = z_err[valid]
            metric["pixel_rmse_z_nm"] = float(np.sqrt(np.mean(z_valid**2)))
            z_range_pred = float(np.max(pred_pixel[valid, 2]) - np.min(pred_pixel[valid, 2]))
            z_range_true = float(np.max(true_pixel[valid, 2]) - np.min(true_pixel[valid, 2]))
            metric["z_range_error_nm"] = float(z_range_pred - z_range_true)
        else:
            metric["pixel_rmse_z_nm"] = float("nan")
            metric["z_range_error_nm"] = float("nan")

        horizon_rows: list[dict[str, Any]] = []
        for idx, horizon in enumerate(self.config.horizons_s):
            pred = pred_horizon[idx]
            true = true_horizon[idx]
            error_xy = float(np.hypot(pred[0] - true[0], pred[1] - true[1]))
            row = {
                "group_id": spec.group_id,
                "run_id": spec.run_id,
                "scenario": spec.scenario,
                "protocol_name": spec.protocol_name,
                "strength_name": spec.strength_name,
                "strength_1_per_K": float(spec.strength_value),
                "member": spec.member,
                "instrument_id": spec.instrument_id,
                "noise_scale": float(noise_scale),
                "track": track,
                "input_set": input_set,
                "xy_cadence": xy_cadence,
                "model_name": model_name,
                "model_role": model_role,
                "observer": bool(observer),
                "horizon_s": float(horizon),
                "pred_x_nm": float(pred[0]),
                "pred_y_nm": float(pred[1]),
                "pred_z_nm": float(pred[2]) if pred.size > 2 else float("nan"),
                "true_x_nm": float(true[0]),
                "true_y_nm": float(true[1]),
                "true_z_nm": float(true[2]),
                "error_x_nm": float(pred[0] - true[0]),
                "error_y_nm": float(pred[1] - true[1]),
                "error_z_nm": float(pred[2] - true[2]) if pred.size > 2 else float("nan"),
                "error_xy_nm": error_xy,
            }
            horizon_rows.append(row)
        return metric, horizon_rows

    def _histories_for_spec(self, spec: EvalRunSpec) -> dict[str, Any]:
        temperature = temperature_history(
            spec.truth,
            decision_time_s=self.config.t0_s,
            latency_s=self.config.temperature_latency_s,
            sigma_C=self.config.temperature_noise_std_C,
            random_seed=int(spec.seeds["temperature"]),
            noise_scale=float(spec.noise_scale),
        )
        dense = dense_xy_history(
            spec.truth,
            end_time_s=self.config.t0_s,
            latency_s=self.config.dense_xy_latency_s,
            sigma_nm=self.config.xy_noise_std_nm,
            random_seed=int(spec.seeds["dense"]),
            noise_scale=float(spec.noise_scale),
        )
        sparse = sparse_frame_xy_history(
            spec.truth,
            end_time_s=self.config.t0_s,
            frame_time_s=self.config.sparse_frame_time_s,
            latency_s=self.config.sparse_xy_latency_s,
            sigma_nm=self.config.xy_noise_std_nm,
            random_seed=int(spec.seeds["sparse"]),
            noise_scale=float(spec.noise_scale),
        )
        return {"temperature": temperature, "dense": dense, "sparse": sparse}

    def _history_for_track(
        self,
        track: str,
        histories: Mapping[str, Any],
        *,
        window_s: float | None = None,
        for_observer: bool = False,
    ) -> XYHistory | None:
        if track in {"T+XY_dense", "D_dense"}:
            history = histories["dense"]
        elif track in {"T+XY_sparse", "D_sparse"}:
            history = histories["sparse"]
        else:
            return None
        if for_observer:
            history = filter_xy_history(
                history,
                decision_time_s=self.config.t0_s,
                window_s=window_s,
            )
        return history

    def _forecast_for_case(
        self,
        *,
        spec: EvalRunSpec,
        model: PhysicalModel,
        context: Mapping[str, Any],
        history: XYHistory | None,
        observer: bool,
        true_pixel: np.ndarray,
        true_horizon: np.ndarray,
        valid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, ObserverFit | None]:
        if context["theta_t0"] is None:
            raise ValueError("Temperature context is unavailable")
        pred_pixel = physical_increment(
            model, context["theta_t0"], context["theta_t_pixel"]
        )
        pred_horizon = physical_increment(
            model, context["theta_t0"], context["theta_horizon"]
        )
        observer_fit: ObserverFit | None = None
        if observer:
            if history is None:
                raise ValueError("Observer forecast requires an XY history")
            window_history = history
            if context.get("theta_t_past") is None:
                raise ValueError("Observer forecast requires past thermal features")
            observer_fit = fit_hidden_mode_observer(
                model,
                theta_past=np.asarray(context["theta_t_past"], dtype=float),
                past_time_s=np.asarray(context["past_time_s"], dtype=float),
                history=window_history,
                decision_time_s=self.config.t0_s,
                prior_std_K=self.config.observer_prior_std_K,
                window_s=self.config.observer_window_s,
                max_abs_prior_sd=self.config.observer_max_abs_prior_sd,
            )
            if not observer_fit.fallback:
                correction_pixel = observer_future_correction(
                    model,
                    theta_future=context["theta_t_pixel"],
                    theta_t0=context["theta_t0"],
                    query_times_s=self._pixel_times(),
                    decision_time_s=self.config.t0_s,
                    delta_K=observer_fit.delta_K,
                )
                correction_horizon = observer_future_correction(
                    model,
                    theta_future=context["theta_t_horizon"],
                    theta_t0=context["theta_t0"],
                    query_times_s=self.horizon_times_s,
                    decision_time_s=self.config.t0_s,
                    delta_K=observer_fit.delta_K,
                )
                pred_pixel = pred_pixel + correction_pixel
                pred_horizon = pred_horizon + correction_horizon
        # Enforce the exact fixed-origin convention at s=0 for the horizon grid
        # only if a caller includes it; the configured horizons are all > 0.
        return pred_pixel, pred_horizon, observer_fit

    # ------------------------------------------------------------------
    # Main evaluation loop
    # ------------------------------------------------------------------
    def _evaluate_run(self, spec: EvalRunSpec) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        scan = self._truth_scan(spec)
        true_pixel = scan.drift_nm.reshape(-1, 3).copy()
        valid = scan.valid_mask.reshape(-1).copy()
        true_horizon = self._truth_horizon_increment(spec)
        histories = self._histories_for_spec(spec)
        temp_history = histories["temperature"]

        model_cases = self._model_cases(spec)
        # Build one U and one T context for each distinct thermal configuration.
        contexts: dict[tuple[tuple[Any, ...], str], dict[str, Any]] = {}
        for model, _, _ in model_cases:
            key = _thermal_key(model.thermal_config)
            if (key, "U") not in contexts:
                contexts[(key, "U")] = self._u_context(spec.protocol_name, model.thermal_config)
            if (key, "T") not in contexts:
                contexts[(key, "T")] = self._t_context(
                    spec.protocol_name, model.thermal_config, temp_history
                )

        # Cache physical forecasts by (model name, context kind).
        physical: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for model, _, _ in model_cases:
            key = _thermal_key(model.thermal_config)
            for kind in ("U", "T"):
                if (model.name, kind) in physical:
                    continue
                context = contexts[(key, kind)]
                if kind == "U":
                    theta_t0 = context["theta_t0"]
                    theta_pixel = context["theta_pixel"]
                    theta_horizon = context["theta_horizon"]
                else:
                    theta_t0 = context["theta_t_t0"]
                    theta_pixel = context["theta_t_pixel"]
                    theta_horizon = context["theta_t_horizon"]
                physical[(model.name, kind)] = (
                    physical_increment(model, theta_t0, theta_pixel),
                    physical_increment(model, theta_t0, theta_horizon),
                )

        metrics_out: list[dict[str, Any]] = []
        predictions_out: list[dict[str, Any]] = []

        def record(
            *,
            track: str,
            input_set: str,
            xy_cadence: str,
            model_name: str,
            model_role: str,
            analytical_control: bool,
            observer: bool,
            axes: tuple[str, ...],
            z_defined: bool,
            pred_pixel: np.ndarray,
            pred_horizon: np.ndarray,
            observer_fit: ObserverFit | None,
            history_for_flags: XYHistory | None,
            history_window: XYHistory | None,
            model: PhysicalModel | None,
        ) -> None:
            history_flags = {
                "history_available": bool(
                    history_for_flags is not None and history_for_flags.n_observations > 0
                ),
                "temperature_available": bool(
                    input_set in {"T", "T+XY"}
                    and temp_history is not None
                    and temp_history.n_observations > 0
                ),
                "xy_available": bool(
                    history_for_flags is not None and history_for_flags.n_observations > 0
                ),
                "n_temperature_observations": (
                    temp_history.n_observations
                    if input_set in {"T", "T+XY"} and temp_history is not None
                    else 0
                ),
                "n_xy_observations_total": (
                    history_for_flags.n_observations if history_for_flags is not None else 0
                ),
                "n_xy_observations_window": (
                    history_window.n_observations if history_window is not None else 0
                ),
            }
            metric, horizon_rows = self._metrics(
                spec=spec,
                track=track,
                input_set=input_set,
                xy_cadence=xy_cadence,
                model_name=model_name,
                model_role=model_role,
                analytical_control=analytical_control,
                observer=observer,
                axes=axes,
                z_defined=z_defined,
                pred_pixel=pred_pixel,
                pred_horizon=pred_horizon,
                true_pixel=true_pixel,
                true_horizon=true_horizon,
                valid=valid,
                history_flags=history_flags,
                observer_fit=observer_fit,
                model=model,
                noise_scale=spec.noise_scale,
            )
            metrics_out.append(metric)
            predictions_out.extend(horizon_rows)

        # Zero-increment persistence in every track.
        zero_horizon = np.zeros((self.horizons_s.size, 2), dtype=float)
        for track, input_set, xy_cadence in (
            ("U", "U", "none"),
            ("T", "T", "none"),
            ("T+XY_dense", "T+XY", "dense"),
            ("T+XY_sparse", "T+XY", "sparse"),
            ("D_dense", "D", "dense"),
            ("D_sparse", "D", "sparse"),
        ):
            history = self._history_for_track(
                track,
                histories,
                for_observer=False,
            )
            record(
                track=track,
                input_set=input_set,
                xy_cadence=xy_cadence,
                model_name="persistence",
                model_role="classical_baseline",
                analytical_control=False,
                observer=False,
                axes=("x", "y"),
                z_defined=False,
                pred_pixel=np.zeros((self._pixel_times().size, 2), dtype=float),
                pred_horizon=zero_horizon,
                observer_fit=None,
                history_for_flags=history,
                history_window=None,
                model=None,
            )

        for track, input_set, xy_cadence in (
            ("U", "U", "none"),
            ("T", "T", "none"),
            ("T+XY_dense", "T+XY", "dense"),
            ("T+XY_sparse", "T+XY", "sparse"),
        ):
            history_full = self._history_for_track(track, histories, for_observer=False)
            history_window = (
                self._history_for_track(
                    track,
                    histories,
                    window_s=self.config.observer_window_s,
                    for_observer=True,
                )
                if input_set == "T+XY"
                else None
            )
            # Constant-velocity baseline is eligible wherever XY history exists.
            if history_full is not None:
                cv_pixel = constant_velocity_increment(
                    history_full,
                    query_times_s=self._pixel_times(),
                    decision_time_s=self.config.t0_s,
                )
                cv_horizon = constant_velocity_increment(
                    history_full,
                    query_times_s=self.horizon_times_s,
                    decision_time_s=self.config.t0_s,
                )
                record(
                    track=track,
                    input_set=input_set,
                    xy_cadence=xy_cadence,
                    model_name="constant_velocity",
                    model_role="classical_baseline",
                    analytical_control=False,
                    observer=False,
                    axes=("x", "y"),
                    z_defined=False,
                    pred_pixel=cv_pixel,
                    pred_horizon=cv_horizon,
                    observer_fit=None,
                    history_for_flags=history_full,
                    history_window=history_window,
                    model=None,
                )

            for model, role, analytical in model_cases:
                key = _thermal_key(model.thermal_config)
                context = contexts[(key, "T" if input_set in {"T", "T+XY"} else "U")]
                context_kind = "T" if input_set in {"T", "T+XY"} else "U"
                pred_pixel, pred_horizon = physical[(model.name, context_kind)]
                record(
                    track=track,
                    input_set=input_set,
                    xy_cadence=xy_cadence,
                    model_name=model.name,
                    model_role=role,
                    analytical_control=analytical,
                    observer=False,
                    axes=model.axes,
                    z_defined=model.z_defined,
                    pred_pixel=pred_pixel,
                    pred_horizon=pred_horizon,
                    observer_fit=None,
                    history_for_flags=history_full,
                    history_window=history_window,
                    model=model,
                )
                if input_set == "T+XY" and history_window is not None:
                    observer_pixel, observer_horizon, fit = self._forecast_for_case(
                        spec=spec,
                        model=model,
                        context=context,
                        history=history_window,
                        observer=True,
                        true_pixel=true_pixel,
                        true_horizon=true_horizon,
                        valid=valid,
                    )
                    record(
                        track=track,
                        input_set=input_set,
                        xy_cadence=xy_cadence,
                        model_name=model.name,
                        model_role=role,
                        analytical_control=analytical,
                        observer=True,
                        axes=model.axes,
                        z_defined=model.z_defined,
                        pred_pixel=observer_pixel,
                        pred_horizon=observer_horizon,
                        observer_fit=fit,
                        history_for_flags=history_full,
                        history_window=history_window,
                        model=model,
                    )
                    # Report prior-scale sensitivity for dense observer cases.
                    # This is a diagnostic on the same past data, not model
                    # selection on the evaluation outcomes.
                    if xy_cadence == "dense":
                        for prior in self.config.observer_prior_sensitivity_K:
                            if abs(float(prior) - float(self.config.observer_prior_std_K)) <= 1.0e-12:
                                continue
                            alt_fit = fit_hidden_mode_observer(
                                model,
                                theta_past=np.asarray(context["theta_t_past"], dtype=float),
                                past_time_s=np.asarray(context["past_time_s"], dtype=float),
                                history=history_window,
                                decision_time_s=self.config.t0_s,
                                prior_std_K=float(prior),
                                window_s=self.config.observer_window_s,
                                max_abs_prior_sd=self.config.observer_max_abs_prior_sd,
                            )
                            self.prior_sensitivity_rows.append(
                                {
                                    "group_id": spec.group_id,
                                    "run_id": spec.run_id,
                                    "scenario": spec.scenario,
                                    "strength_name": spec.strength_name,
                                    "protocol_name": spec.protocol_name,
                                    "track": track,
                                    "xy_cadence": xy_cadence,
                                    "model_name": model.name,
                                    "prior_std_K": float(prior),
                                    "fallback": bool(alt_fit.fallback),
                                    "fallback_reason": alt_fit.fallback_reason,
                                    "n_observation_units": int(alt_fit.n_observation_units),
                                    "condition_number": (
                                        float(alt_fit.condition_number)
                                        if alt_fit.condition_number is not None
                                        else float("nan")
                                    ),
                                    "delta_frame_K": (
                                        float(alt_fit.delta_K[0])
                                        if not alt_fit.fallback
                                        else float("nan")
                                    ),
                                    "delta_scanner_K": (
                                        float(alt_fit.delta_K[1])
                                        if not alt_fit.fallback
                                        else float("nan")
                                    ),
                                }
                            )

        # XY-only trajectory baselines with no temperature input and no future
        # program.  This must be a separate loop so that the D track never
        # receives a physical model forecast.
        for track, input_set, xy_cadence in (
            ("D_dense", "D", "dense"),
            ("D_sparse", "D", "sparse"),
        ):
            history_full = self._history_for_track(track, histories, for_observer=False)
            if history_full is None:
                continue
            cv_pixel = constant_velocity_increment(
                history_full,
                query_times_s=self._pixel_times(),
                decision_time_s=self.config.t0_s,
            )
            cv_horizon = constant_velocity_increment(
                history_full,
                query_times_s=self.horizon_times_s,
                decision_time_s=self.config.t0_s,
            )
            record(
                track=track,
                input_set=input_set,
                xy_cadence=xy_cadence,
                model_name="constant_velocity",
                model_role="classical_baseline",
                analytical_control=False,
                observer=False,
                axes=("x", "y"),
                z_defined=False,
                pred_pixel=cv_pixel,
                pred_horizon=cv_horizon,
                observer_fit=None,
                history_for_flags=history_full,
                history_window=None,
                model=None,
            )
        return metrics_out, predictions_out

    # ------------------------------------------------------------------
    # Aggregation and comparisons
    # ------------------------------------------------------------------
    def _write_tables(
        self,
        metrics: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
    ) -> None:
        metrics_df = pd.DataFrame(metrics)
        predictions_df = pd.DataFrame(predictions)
        metrics_df.to_csv(self.results_dir / "run_metrics.csv", index=False)
        predictions_df.to_csv(self.results_dir / "run_predictions.csv", index=False)
        group = [
            "scenario",
            "protocol_name",
            "strength_name",
            "strength_1_per_K",
            "track",
            "input_set",
            "xy_cadence",
            "observer",
            "model_name",
            "model_role",
            "analytical_control",
        ]
        summary = (
            metrics_df.groupby(group, dropna=False)
            .agg(
                n_runs=("run_id", "size"),
                n_groups=("group_id", "nunique"),
                mean_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "mean"),
                median_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "median"),
                sd_pixel_rmse_xy_nm=("pixel_rmse_xy_nm", "std"),
                mean_pixel_rmse_x_nm=("pixel_rmse_x_nm", "mean"),
                mean_pixel_rmse_y_nm=("pixel_rmse_y_nm", "mean"),
                mean_pixel_rmse_z_nm=("pixel_rmse_z_nm", "mean"),
                mean_z_range_error_nm=("z_range_error_nm", "mean"),
                fraction_z_predicted=("z_predicted", "mean"),
                mean_endpoint_error_xy_nm=("endpoint_error_xy_nm", "mean"),
                mean_observer_fallback=("observer_fallback", "mean"),
            )
            .reset_index()
        )
        summary.to_csv(self.results_dir / "summary_by_scenario.csv", index=False)

    def _group_means(
        self,
        metrics: pd.DataFrame,
        *,
        filters: Mapping[str, Any],
        metric: str,
        model_name: str,
        observer: bool | None = None,
    ) -> pd.Series:
        selected = metrics.copy()
        for key, value in filters.items():
            selected = selected[selected[key] == value]
        if observer is not None:
            selected = selected[selected["observer"] == bool(observer)]
        selected = selected[selected["model_name"] == model_name]
        if selected.empty:
            return pd.Series(dtype=float)
        return selected.groupby("group_id")[metric].mean()

    def _bootstrap_comparison(
        self,
        metrics: pd.DataFrame,
        *,
        label: str,
        filters_a: Mapping[str, Any],
        model_a: str,
        observer_a: bool | None,
        filters_b: Mapping[str, Any],
        model_b: str,
        observer_b: bool | None,
        metric: str = "pixel_rmse_xy_nm",
    ) -> dict[str, Any] | None:
        a = self._group_means(
            metrics, filters=filters_a, metric=metric, model_name=model_a, observer=observer_a
        )
        b = self._group_means(
            metrics, filters=filters_b, metric=metric, model_name=model_b, observer=observer_b
        )
        common = a.index.intersection(b.index)
        if len(common) < 2:
            return None
        diff = (a.loc[common] - b.loc[common]).to_numpy(dtype=float)
        rng = np.random.default_rng(
            stable_seed(self.config.bootstrap_seed, "bootstrap", label)
        )
        n = len(diff)
        draws = rng.choice(diff, size=(self.config.bootstrap_replicates, n), replace=True)
        means = draws.mean(axis=1)
        alpha = (1.0 - self.config.bootstrap_confidence) / 2.0
        low = float(np.quantile(means, alpha))
        high = float(np.quantile(means, 1.0 - alpha))
        return {
            "comparison": label,
            "metric": metric,
            "model_a": model_a,
            "observer_a": bool(observer_a) if observer_a is not None else None,
            "model_b": model_b,
            "observer_b": bool(observer_b) if observer_b is not None else None,
            "n_groups": int(n),
            "mean_a_nm": float(np.mean(a.loc[common])),
            "mean_b_nm": float(np.mean(b.loc[common])),
            "mean_difference_a_minus_b_nm": float(np.mean(diff)),
            "ci_low_nm": low,
            "ci_high_nm": high,
            "fraction_groups_a_better": float(np.mean(diff < 0.0)),
            "confound_note": "",
        }

    def _write_comparisons(self, metrics: pd.DataFrame) -> None:
        rows: list[dict[str, Any]] = []
        # Matched control: does adding T or XY help the correctly specified
        # family, and can a hidden observer overfit?
        base = {"scenario": SCENARIO_MATCHED}
        specs = [
            dict(
                label="matched_M3_T_minus_U",
                filters_a={**base, "track": "T"},
                model_a="M3",
                observer_a=False,
                filters_b={**base, "track": "U"},
                model_b="M3",
                observer_b=False,
            ),
            dict(
                label="matched_M3_TplusXYdense_noobs_minus_T",
                filters_a={**base, "track": "T+XY_dense"},
                model_a="M3",
                observer_a=False,
                filters_b={**base, "track": "T"},
                model_b="M3",
                observer_b=False,
            ),
            dict(
                label="matched_M3_TplusXYsparse_noobs_minus_T",
                filters_a={**base, "track": "T+XY_sparse"},
                model_a="M3",
                observer_a=False,
                filters_b={**base, "track": "T"},
                model_b="M3",
                observer_b=False,
            ),
            dict(
                label="matched_M3_TplusXYdense_observer_minus_noobserver",
                filters_a={**base, "track": "T+XY_dense"},
                model_a="M3",
                observer_a=True,
                filters_b={**base, "track": "T+XY_dense"},
                model_b="M3",
                observer_b=False,
            ),
            dict(
                label="matched_M3_TplusXYsparse_observer_minus_noobserver",
                filters_a={**base, "track": "T+XY_sparse"},
                model_a="M3",
                observer_a=True,
                filters_b={**base, "track": "T+XY_sparse"},
                model_b="M3",
                observer_b=False,
            ),
            dict(
                label="matched_TCpl_matched_T_minus_M3_T",
                filters_a={**base, "track": "T"},
                model_a="TCpl_matched",
                observer_a=False,
                filters_b={**base, "track": "T"},
                model_b="M3",
                observer_b=False,
            ),
            dict(
                label="matched_nominal_control_T_minus_M3_T",
                filters_a={**base, "track": "T"},
                model_a="NominalControl",
                observer_a=False,
                filters_b={**base, "track": "T"},
                model_b="M3",
                observer_b=False,
            ),
        ]
        # Temperature-dependent strength groups, evaluated separately.
        temp = {"scenario": SCENARIO_TEMPERATURE}
        for strength in ("low", "nominal", "high"):
            f = {**temp, "strength_name": strength}
            specs.extend(
                [
                    dict(
                        label=f"temp_{strength}_TCpl_T_minus_M3_T",
                        filters_a={**f, "track": "T"},
                        model_a="TCpl_nominal",
                        observer_a=False,
                        filters_b={**f, "track": "T"},
                        model_b="M3",
                        observer_b=False,
                    ),
                    dict(
                        label=f"temp_{strength}_TCpl_U_minus_M3_U",
                        filters_a={**f, "track": "U"},
                        model_a="TCpl_nominal",
                        observer_a=False,
                        filters_b={**f, "track": "U"},
                        model_b="M3",
                        observer_b=False,
                    ),
                    dict(
                        label=f"temp_{strength}_TCpl_TplusXYdense_observer_minus_noobserver",
                        filters_a={**f, "track": "T+XY_dense"},
                        model_a="TCpl_nominal",
                        observer_a=True,
                        filters_b={**f, "track": "T+XY_dense"},
                        model_b="TCpl_nominal",
                        observer_b=False,
                    ),
                    dict(
                        label=f"temp_{strength}_M3_TplusXYdense_observer_minus_noobserver",
                        filters_a={**f, "track": "T+XY_dense"},
                        model_a="M3",
                        observer_a=True,
                        filters_b={**f, "track": "T+XY_dense"},
                        model_b="M3",
                        observer_b=False,
                    ),
                ]
            )
        # Paired hidden-frame controls.
        paired = {"scenario": SCENARIO_PAIRED_NOMINAL}
        for strength_name in ("paired",):
            f = {**paired, "strength_name": strength_name}
            specs.extend(
                [
                    dict(
                        label="paired_nominal_NominalControl_XYdense_observer_minus_U",
                        filters_a={**f, "track": "T+XY_dense"},
                        model_a="NominalControl",
                        observer_a=True,
                        filters_b={**f, "track": "U"},
                        model_b="NominalControl",
                        observer_b=False,
                    ),
                    dict(
                        label="paired_nominal_NominalControl_XYsparse_observer_minus_U",
                        filters_a={**f, "track": "T+XY_sparse"},
                        model_a="NominalControl",
                        observer_a=True,
                        filters_b={**f, "track": "U"},
                        model_b="NominalControl",
                        observer_b=False,
                    ),
                    dict(
                        label="paired_nominal_M3_XYdense_observer_minus_U",
                        filters_a={**f, "track": "T+XY_dense"},
                        model_a="M3",
                        observer_a=True,
                        filters_b={**f, "track": "U"},
                        model_b="M3",
                        observer_b=False,
                    ),
                ]
            )
        # Secondary paired instrument control and its recomputed bound.
        paired_i0 = {"scenario": SCENARIO_PAIRED_I0}
        f = {**paired_i0, "strength_name": "paired"}
        specs.extend(
            [
                dict(
                    label="paired_i0_I0Control_XYdense_observer_minus_U",
                    filters_a={**f, "track": "T+XY_dense"},
                    model_a="I0Control",
                    observer_a=True,
                    filters_b={**f, "track": "U"},
                    model_b="I0Control",
                    observer_b=False,
                ),
                dict(
                    label="paired_i0_I0Control_XYsparse_observer_minus_U",
                    filters_a={**f, "track": "T+XY_sparse"},
                    model_a="I0Control",
                    observer_a=True,
                    filters_b={**f, "track": "U"},
                    model_b="I0Control",
                    observer_b=False,
                ),
                dict(
                    label="paired_i0_M3_XYdense_observer_minus_U",
                    filters_a={**f, "track": "T+XY_dense"},
                    model_a="M3",
                    observer_a=True,
                    filters_b={**f, "track": "U"},
                    model_b="M3",
                    observer_b=False,
                ),
            ]
        )
        # Zero-shot transfer.
        transfer = {"scenario": SCENARIO_TRANSFER}
        specs.extend(
            [
                dict(
                    label="transfer_M3_T_minus_U",
                    filters_a={**transfer, "track": "T"},
                    model_a="M3",
                    observer_a=False,
                    filters_b={**transfer, "track": "U"},
                    model_b="M3",
                    observer_b=False,
                ),
                dict(
                    label="transfer_TCpl_matched_T_minus_M3_T",
                    filters_a={**transfer, "track": "T"},
                    model_a="TCpl_matched",
                    observer_a=False,
                    filters_b={**transfer, "track": "T"},
                    model_b="M3",
                    observer_b=False,
                ),
                dict(
                    label="transfer_M3_TplusXYdense_observer_minus_noobserver",
                    filters_a={**transfer, "track": "T+XY_dense"},
                    model_a="M3",
                    observer_a=True,
                    filters_b={**transfer, "track": "T+XY_dense"},
                    model_b="M3",
                    observer_b=False,
                ),
            ]
        )
        for spec in specs:
            result = self._bootstrap_comparison(metrics, **spec)
            if result is not None:
                rows.append(result)
        pd.DataFrame(rows).to_csv(self.results_dir / "model_comparisons.csv", index=False)

    def _variability_summary(self, metrics: pd.DataFrame) -> None:
        rows: list[dict[str, Any]] = []
        for scenario in (
            SCENARIO_MATCHED,
            SCENARIO_TEMPERATURE,
            SCENARIO_PAIRED_NOMINAL,
            SCENARIO_PAIRED_I0,
            SCENARIO_TRANSFER,
        ):
            for model_name in sorted(metrics["model_name"].unique()):
                selected = metrics[
                    (metrics["scenario"] == scenario)
                    & (metrics["model_name"] == model_name)
                    & (metrics["track"] == "T+XY_dense")
                    & (metrics["observer"] == False)
                ]
                if selected.empty:
                    continue
                for instrument, group in selected.groupby("instrument_id"):
                    group_means = group.groupby("group_id")["pixel_rmse_xy_nm"].mean()
                    rows.append(
                        {
                            "scenario": scenario,
                            "model_name": model_name,
                            "instrument_id": instrument,
                            "n_groups": int(group_means.size),
                            "mean_pixel_rmse_xy_nm": float(group_means.mean()),
                            "sd_across_groups_nm": float(group_means.std(ddof=1))
                            if group_means.size > 1
                            else float("nan"),
                            "scope": "within-instrument repeated groups",
                        }
                    )
        pd.DataFrame(rows).to_csv(
            self.results_dir / "variability_within_instrument.csv", index=False
        )
        between_rows: list[dict[str, Any]] = []
        for scenario in (
            SCENARIO_MATCHED,
            SCENARIO_TEMPERATURE,
            SCENARIO_PAIRED_NOMINAL,
            SCENARIO_PAIRED_I0,
            SCENARIO_TRANSFER,
        ):
            for model_name in sorted(metrics["model_name"].unique()):
                selected = metrics[
                    (metrics["scenario"] == scenario)
                    & (metrics["model_name"] == model_name)
                    & (metrics["track"] == "T+XY_dense")
                    & (metrics["observer"] == False)
                ]
                if selected.empty:
                    continue
                per_instrument_means = []
                within_sds = []
                for instrument, group in selected.groupby("instrument_id"):
                    group_means = group.groupby("group_id")["pixel_rmse_xy_nm"].mean()
                    per_instrument_means.append(float(group_means.mean()))
                    if group_means.size > 1:
                        within_sds.append(float(group_means.std(ddof=1)))
                between_rows.append(
                    {
                        "scenario": scenario,
                        "model_name": model_name,
                        "track": "T+XY_dense",
                        "n_instruments": int(len(per_instrument_means)),
                        "between_instrument_mean_nm": float(np.mean(per_instrument_means)),
                        "between_instrument_sd_nm": (
                            float(np.std(per_instrument_means, ddof=1))
                            if len(per_instrument_means) > 1
                            else float("nan")
                        ),
                        "mean_within_instrument_sd_nm": (
                            float(np.mean(within_sds)) if within_sds else float("nan")
                        ),
                    }
                )
        pd.DataFrame(between_rows).to_csv(
            self.results_dir / "variability_by_instrument.csv", index=False
        )

    # ------------------------------------------------------------------
    # Audit of the preserved Phase 1/2 starting point
    # ------------------------------------------------------------------
    def _audit_phase2_baseline(self) -> dict[str, Any]:
        root = self.project_root
        phase2_scan = load_scan_config(root / "configs" / "scan.yaml")
        p5 = self.protocols["P5"]
        stored_images = np.load(root / "results" / "phase2" / "validation" / "images.npz")
        stored_predictions = np.load(
            root / "results" / "phase2" / "validation" / "model_predictions.npz"
        )
        stored_metrics = json.load(
            (root / "results" / "phase2" / "validation" / "model_comparison.json").open(
                "r", encoding="utf-8"
            )
        )
        audit: dict[str, Any] = {
            "phase2_p5_baseline": {},
            "starting_point": {
                "reported_legacy_tests": 106,
                "reported_p5_advantage": "sequential M2 slightly better than joint M3 on P5 image RMSE",
            },
            "audit_checks": {},
            "note": "The Phase 2 results are read-only inputs; Phase 3A writes only below results/phase3/3a.",
        }
        with (root / "configs" / "phase2_calibration.yaml").open(
            "r", encoding="utf-8"
        ) as handle:
            phase2_calibration = yaml.safe_load(handle) or {}
        from .state_space import equivalence_to_phase1

        equivalence = equivalence_to_phase1(
            self.protocols["P1"], self.instrument_nominal.thermal
        )
        phase2_truth = np.load(
            root
            / "results"
            / "phase2"
            / "synthetic_benchmark"
            / "ground_truth"
            / "matched"
            / "I0"
            / "P5__nominal.npz"
        )
        audit["audit_checks"] = {
            "fit_tolerance_phase2_thermal_identification": phase2_calibration.get(
                "thermal_identification", {}
            ),
            "fit_tolerance_phase2_joint_calibration": phase2_calibration.get(
                "joint_calibration", {}
            ),
            "generator_vs_state_space_solver": equivalence,
            "time_alignment_p5_prediction_vs_truth": {
                "exact_match": bool(
                    np.allclose(
                        stored_predictions["P5_M3_joint_identifiable_time_s"],
                        phase2_truth["time_s"],
                        rtol=0.0,
                        atol=0.0,
                    )
                ),
                "max_abs_difference_s": float(
                    np.max(
                        np.abs(
                            stored_predictions["P5_M3_joint_identifiable_time_s"]
                            - phase2_truth["time_s"]
                        )
                    )
                ),
            },
            "reference_handling": {
                "phase2_observation_reference": "reference_time_s=0, instantaneous in the preserved benchmark",
                "phase2_uncertainty_intervals": "computed on the stored P5 1 s grid with exact time alignment",
                "phase3_dense_reference": "d(t)-d(0); t=0 is the known synthetic start",
                "phase3_sparse_reference": "frame mean relative to reference frame 0",
            },
            "sensor_bias": {
                "phase1_phase2_generator": "zero bias in the nominal synthetic benchmark",
                "phase3_generator": "zero bias; paired members share the same realized sensor noise",
                "phase3_conditioning": "known/declared bias is subtracted; no bias is estimated from test data",
            },
            "observation_release": {
                "phase2_benchmark": "instantaneous 1 s observations in the preserved benchmark",
                "phase3_dense": "1 s synthetic diagnostic with 0.5 s processing latency",
                "phase3_sparse": "240 s frame means with 5 s release latency",
            },
        }
        for name, image_key, prediction_key, param_key in (
            ("M2_calibrated_coupling", "P5_M2_calibrated_coupling_image_nm", "P5_M2_calibrated_coupling_drift_nm", "M2"),
            ("M3_joint_identifiable", "P5_M3_joint_identifiable_image_nm", "P5_M3_joint_identifiable_drift_nm", "M3"),
        ):
            model = self.models[param_key]
            thermal = simulate_thermal_state_space(
                p5, model.thermal_config, output_times_s=np.asarray(p5.time_grid(), dtype=float)
            )
            drift = compute_drift(
                thermal,
                DriftModelConfig(
                    coupling_matrix_nm_per_K=tuple(
                        tuple(float(v) for v in row) for row in model.base_coupling
                    )
                ),
            )
            scan = simulate_raster_scan(drift, self.surface, phase2_scan, p5)
            truth_image = stored_images[f"P5_ground_truth_image_nm"]
            image_rmse = float(np.sqrt(np.mean((scan.image_xyz_nm - truth_image) ** 2)))
            drift_reproduced = drift.displacement_nm
            drift_stored = stored_predictions[prediction_key]
            drift_max_diff = float(np.max(np.abs(drift_reproduced - drift_stored)))
            audit["phase2_p5_baseline"][name] = {
                "reproduced_image_rmse_vs_stored_ground_truth_nm": image_rmse,
                "stored_image_rmse_nm": float(
                    stored_metrics["P5"][name]["image_metrics"]["predicted_vs_ground_truth_distorted"]["rmse_nm"]
                ),
                "image_rmse_abs_difference_nm": float(
                    abs(
                        image_rmse
                        - float(
                            stored_metrics["P5"][name]["image_metrics"]["predicted_vs_ground_truth_distorted"]["rmse_nm"]
                        )
                    )
                ),
                "max_abs_drift_difference_vs_stored_nm": drift_max_diff,
                "scan_start_time_s": float(scan.scan_start_time_s),
                "scan_end_time_s": float(scan.scan_end_time_s),
            }
        m2 = audit["phase2_p5_baseline"]["M2_calibrated_coupling"]
        m3 = audit["phase2_p5_baseline"]["M3_joint_identifiable"]
        audit["phase2_p5_baseline"]["m2_minus_m3_image_rmse_nm"] = float(
            m2["reproduced_image_rmse_vs_stored_ground_truth_nm"]
            - m3["reproduced_image_rmse_vs_stored_ground_truth_nm"]
        )
        (self.results_dir / "audit" / "phase2_baseline_audit.json").write_text(
            json.dumps(_jsonable(audit), indent=2) + "\n", encoding="utf-8"
        )
        return audit

    def _audit_phase2_coverage(self) -> dict[str, Any]:
        root = self.project_root
        arrays = np.load(root / "results" / "phase2" / "uncertainty" / "uncertainty_arrays.npz")
        truth = np.load(
            root
            / "results"
            / "phase2"
            / "synthetic_benchmark"
            / "ground_truth"
            / "matched"
            / "I0"
            / "P5__nominal.npz"
        )
        report = json.load(
            (root / "results" / "phase2" / "uncertainty" / "uncertainty_report.json").open(
                "r", encoding="utf-8"
            )
        )
        time = arrays["time_s"]
        true_time = truth["time_s"]
        if time.shape != true_time.shape or not np.allclose(time, true_time, rtol=0.0, atol=0.0):
            raise RuntimeError("Phase 2 coverage audit time grids are not exactly aligned")
        # Recompute the stored predictive coverage with the same independent
        # noise stream and the documented per-time denominator.
        rng = np.random.default_rng(int(report["config"]["random_seed"]) + 404)
        true_drift = truth["drift_nm"]
        drift_sigma = [
            float(v)
            for v in report.get("measurement_uncertainty", {}).get(
                "drift_std_nm", [0.75, 0.75, 0.20]
            )
        ]
        temperature_sigma = float(
            report.get("measurement_uncertainty", {}).get(
                "temperature_std_C", 0.035
            )
        )
        coverage: dict[str, Any] = {
            "estimand": (
                "empirical predictive-interval coverage for new independent Gaussian "
                "drift observations conditional on the fitted model"
            ),
            "nominal_level": float(report["config"]["confidence_level"]),
            "denominator": {
                "replicates": int(report["config"]["n_coverage_replicates"]),
                "time_points_per_replicate": int(true_drift.shape[0]),
                "per_axis_reporting": "mean of 100 per-replicate fractions, each over 2401 time points",
                "total_scored_points_per_axis": int(
                    report["config"]["n_coverage_replicates"] * true_drift.shape[0]
                ),
            },
            "reported_prediction_coverage": dict(
                report["coverage"]["prediction_interval_drift_fraction_within_new_observations"]
            ),
            "reported_holder_prediction_coverage": float(
                report["coverage"]["prediction_interval_holder_temperature_fraction_within_new_observations"]
            ),
            "recomputed_prediction_coverage": {},
            "parameter_interval_coverage": dict(
                report["coverage"]["parameter_interval_drift_fraction_within"]
            ),
            "parameter_interval_holder_coverage": list(
                report["coverage"]["parameter_interval_holder_temperature_fraction_within"]
            ),
            "sensor_2_audit": {},
            "time_alignment": {
                "exact_match": bool(np.allclose(time, true_time, rtol=0.0, atol=0.0)),
                "max_abs_time_difference_s": float(np.max(np.abs(time - true_time))),
            },
            "distinction": (
                "The ~82% figure is predictive coverage of new observations, not the "
                "parameter-interval coverage (which is reported separately and is "
                "near 100% for most drift axes)."
            ),
        }
        for i, axis in enumerate(("x", "y", "z")):
            inside = []
            for _ in range(int(report["config"]["n_coverage_replicates"])):
                noisy = true_drift[:, i] + rng.normal(
                    0.0, drift_sigma[i], size=true_drift[:, i].size
                )
                inside.append(
                    float(
                        np.mean(
                            (noisy >= arrays["drift_prediction_lower_nm"][:, i])
                            & (noisy <= arrays["drift_prediction_upper_nm"][:, i])
                        )
                    )
                )
            coverage["recomputed_prediction_coverage"][axis] = float(np.mean(inside))
        # Holder-temperature predictive coverage is also recomputed.
        true_temp = truth["sensor_true_C"]
        temp_inside = []
        for _ in range(int(report["config"]["n_coverage_replicates"])):
            noisy = true_temp + rng.normal(0.0, temperature_sigma, size=true_temp.shape)
            temp_inside.append(
                float(
                    np.mean(
                        (noisy >= arrays["temperature_prediction_lower_C"][:, :4])
                        & (noisy <= arrays["temperature_prediction_upper_C"][:, :4])
                    )
                )
            )
        coverage["recomputed_holder_prediction_coverage"] = float(np.mean(temp_inside))
        # Sensor 2 is the coverage failure singled out in the Phase 2 report.
        lower = arrays["temperature_parameter_lower_C"][:, 1]
        upper = arrays["temperature_parameter_upper_C"][:, 1]
        midpoint = 0.5 * (lower + upper)
        residual = midpoint - true_temp[:, 1]
        coverage["sensor_2_audit"] = {
            "parameter_interval_coverage": float(
                report["coverage"]["parameter_interval_holder_temperature_fraction_within"][1]
            ),
            "mean_signed_midpoint_minus_truth_C": float(np.mean(residual)),
            "max_abs_midpoint_minus_truth_C": float(np.max(np.abs(residual))),
            "mean_interval_width_C": float(np.mean(upper - lower)),
            "widest_local_bias_time_s": float(time[int(np.argmax(np.abs(residual)))]),
            "interpretation": (
                "The local interval is very narrow and does not cover a small "
                "time-varying fit bias; this is parameter-interval under-coverage, "
                "distinct from the ~82% predictive-interval under-coverage."
            ),
        }
        (self.results_dir / "audit" / "phase2_coverage_audit.json").write_text(
            json.dumps(_jsonable(coverage), indent=2) + "\n", encoding="utf-8"
        )
        return coverage

    # ------------------------------------------------------------------
    # Manifest, environment, outputs
    # ------------------------------------------------------------------
    def _write_environment_and_config(self) -> None:
        import matplotlib
        import scipy

        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "pyyaml": yaml.__version__,
            "mode": self.mode_name,
            "stage": "3a",
            "synthetic_only": True,
            "neural_networks_trained": False,
        }
        (self.results_dir / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8"
        )
        payload = config_as_dict(self.config)
        payload["selected_mode"] = {
            "name": self.mode_name,
            "n_groups": self.mode.n_groups,
            "n_transfer_groups": self.mode.n_transfer_groups,
        }
        (self.results_dir / "phase3a_config.json").write_text(
            json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8"
        )
        # Local snapshots do not touch Phase 1/2 files.
        snapshot_dir = self.results_dir / "config_snapshots"
        snapshot_dir.mkdir(exist_ok=True)
        for name in ("phase3.yaml", "phase3_sealed_protocols.yaml"):
            shutil.copy2(
                self.project_root / "configs" / name,
                snapshot_dir / name,
            )

    def _write_frozen_models(self) -> None:
        payload: dict[str, Any] = {}
        for name, model in self.models.items():
            payload[name] = {
                "name": model.name,
                "source": model.source,
                "axes": list(model.axes),
                "z_defined": model.z_defined,
                "thermal": model.thermal_config.to_dict(),
                "base_coupling_nm_per_K": model.base_coupling.tolist(),
            }
        payload["NominalControl"] = {
            "name": self.nominal_model.name,
            "source": self.nominal_model.source,
            "thermal": self.nominal_model.thermal_config.to_dict(),
            "base_coupling_nm_per_K": self.nominal_model.base_coupling.tolist(),
            "explicitly_analytical_control": True,
        }
        payload["I0Control"] = {
            "name": self.i0_control.name,
            "source": self.i0_control.source,
            "thermal": self.i0_control.thermal_config.to_dict(),
            "base_coupling_nm_per_K": self.i0_control.base_coupling.tolist(),
            "explicitly_analytical_control": True,
        }
        (self.results_dir / "frozen_models.json").write_text(
            json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8"
        )

    def _write_calibration_fits(self) -> None:
        payload = {
            "calibration_protocols": list(self.config.calibration_protocols),
            "calibration_runs": self.calibration_records,
            "fits": {
                key: {
                    "model_name": model.name,
                    "base_coupling_nm_per_K": model.base_coupling.tolist(),
                    "interaction_coupling_nm_per_K": (
                        None
                        if model.interaction_coupling is None
                        else model.interaction_coupling.tolist()
                    ),
                    "z_defined": model.z_defined,
                    "fit_metadata": _jsonable(model.fit_metadata),
                }
                for key, model in self.calibration_models.items()
            },
            "design_note": (
                "The temperature-interaction extension is calibrated once at the declared "
                "nominal Phase 2 coupling strength and once at the matched control strength. "
                "Evaluation strength labels are used only for stratification; they are not "
                "passed to any inference or feature-construction function."
            ),
        }
        (self.results_dir / "calibration_fits.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    def _write_split_manifest(self, metrics: pd.DataFrame) -> None:
        sealed = sealed_design_manifest(self.project_root)
        groups = sorted(metrics["group_id"].unique().tolist())
        payload = {
            "stage": "3a",
            "mode": self.mode_name,
            "random_seed": int(self.config.random_seed),
            "development_protocol_cycle": list(self.config.development_protocol_cycle),
            "calibration_protocols": list(self.config.calibration_protocols),
            "excluded_inspected_protocol": "P5",
            "paired_protocol": self.config.paired_protocol,
            "transfer_protocol": self.config.transfer_protocol,
            "transfer_instruments": list(self.config.transfer_instruments),
            "transfer_calibration_budget": "none (zero-shot)",
            "same_instrument_generalization": (
                "M2/M3 are frozen from Phase 2 I0 calibration; TCpl_matched and "
                "TCpl_nominal are fitted on independent Phase 3 calibration runs. "
                "Evaluation runs use independent noise seeds and are grouped before "
                "window extraction."
            ),
            "groups": groups,
            "n_groups": len(groups),
            "split_unit": "whole latent run; paired members and shared noise draws remain grouped",
            "grouping": {
                "matched": "one latent run per group",
                "temperature_coupling": "low/nominal/high strength members share one latent group and noise draws",
                "paired_hidden_nominal": "plus/minus frame perturbation members share one group and noise draws",
                "paired_hidden_i0": "plus/minus frame perturbation members share one group and noise draws",
                "transfer": "two never-trained instruments share one group and noise draws; no calibration budget",
            },
            "sealed_final_design": sealed,
            "hashes": {
                "phase3.yaml": file_sha256(self.project_root / "configs" / "phase3.yaml"),
                "phase3_sealed_protocols.yaml": file_sha256(
                    self.project_root / "configs" / "phase3_sealed_protocols.yaml"
                ),
                "phase2_protocols.yaml": file_sha256(
                    self.project_root / "configs" / "phase2_protocols.yaml"
                ),
                "instrument.yaml": file_sha256(
                    self.project_root / "configs" / "instrument.yaml"
                ),
                "scan.yaml": file_sha256(self.project_root / "configs" / "scan.yaml"),
            },
        }
        (self.results_dir / "split_manifest.json").write_text(
            json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8"
        )

    def _write_replication_plan(self, metrics: pd.DataFrame) -> None:
        # Use the pilot group-level SD of the paired M3 dense-observer versus
        # no-observer difference as the variance input for a precision target.
        comparison = self._group_means(
            metrics,
            filters={"scenario": SCENARIO_TEMPERATURE, "track": "T+XY_dense"},
            metric="pixel_rmse_xy_nm",
            model_name="M3",
            observer=True,
        )
        baseline = self._group_means(
            metrics,
            filters={"scenario": SCENARIO_TEMPERATURE, "track": "T+XY_dense"},
            metric="pixel_rmse_xy_nm",
            model_name="M3",
            observer=False,
        )
        common = comparison.index.intersection(baseline.index)
        diffs = (
            comparison.loc[common] - baseline.loc[common]
        ).to_numpy(dtype=float) if len(common) else np.asarray([], dtype=float)
        if diffs.size >= 2:
            sd = float(np.std(diffs, ddof=1))
        else:
            sd = float("nan")
        z = 1.959963984540054
        half = float(self.config.research_precision_half_width_nm)
        n_required = (
            None if not np.isfinite(sd) or sd <= 0.0 else int(np.ceil((z * sd / half) ** 2))
        )
        payload = {
            "pilot_groups": int(self.mode.n_groups),
            "precision_target_half_width_nm": half,
            "pilot_paired_difference_sd_nm": sd,
            "normal_approximation_n_required": n_required,
            "recommended_research_groups": (
                None
                if n_required is None
                else int(max(30, min(n_required, 200)))
            ),
            "note": (
                "This is a rough normal-approximation design calculation using the "
                "pilot group-level paired SD. The pilot is small and these groups are "
                "not a substitute for the sealed Phase 3C confirmation set."
            ),
        }
        (self.results_dir / "replication_plan.json").write_text(
            json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8"
        )

    def _write_paired_analysis(self, predictions: pd.DataFrame) -> None:
        """Numerical verification of the paired hidden-frame analytical bound."""

        results: dict[str, Any] = {
            "nominal_control": {},
            "secondary_i0_control": {},
            "note": (
                "The paired bound is pair-specific. It is not an experimental noise "
                "floor and does not apply to arbitrary protocols. For a shared point "
                "prediction, at least one member of a pair must have endpoint error "
                "at least half the true pair separation."
            ),
        }
        for scenario, key, b_xf, tau in (
            (
                SCENARIO_PAIRED_NOMINAL,
                "nominal_control",
                float(self.instrument_nominal.thermo_mechanical.matrix[0, 3]),
                float(self.instrument_nominal.thermal.tau_frame_s),
            ),
            (
                SCENARIO_PAIRED_I0,
                "secondary_i0_control",
                float(self.i0.coupling_matrix_nm_per_K[0, 3]),
                float(self.i0.thermal.tau_frame_s),
            ),
        ):
            selected = predictions[predictions["scenario"] == scenario]
            if selected.empty:
                results[key] = {"available": False}
                continue
            separation = theoretical_paired_x_separation(
                self.config.frame_time_s, b_xf, self.config.paired_a_K, tau
            )
            half = separation / 2.0
            groups = []
            for group_id, group in selected.groupby("group_id"):
                plus = group[group["member"] == "plus"]
                minus = group[group["member"] == "minus"]
                if plus.empty or minus.empty:
                    continue
                # True endpoint increment (same across models; use any row).
                ref = plus[
                    (plus["track"] == "U")
                    & (plus["horizon_s"] == float(self.config.frame_time_s))
                ].iloc[0]
                ref_m = minus[
                    (minus["track"] == "U")
                    & (minus["horizon_s"] == float(self.config.frame_time_s))
                ].iloc[0]
                true_plus = np.asarray([ref["true_x_nm"], ref["true_y_nm"]], dtype=float)
                true_minus = np.asarray([ref_m["true_x_nm"], ref_m["true_y_nm"]], dtype=float)
                observed_x_separation = float(abs(true_plus[0] - true_minus[0]))
                observed_xy_separation = float(np.linalg.norm(true_plus - true_minus))
                shared_checks = []
                for (model_name, track, horizon), pair_rows in group.groupby(
                    ["model_name", "track", "horizon_s"]
                ):
                    if float(horizon) != float(self.config.frame_time_s):
                        continue
                    p_plus = pair_rows[pair_rows["member"] == "plus"]
                    p_minus = pair_rows[pair_rows["member"] == "minus"]
                    if p_plus.empty or p_minus.empty:
                        continue
                    pred_plus = np.asarray(
                        [p_plus.iloc[0]["pred_x_nm"], p_plus.iloc[0]["pred_y_nm"]],
                        dtype=float,
                    )
                    pred_minus = np.asarray(
                        [p_minus.iloc[0]["pred_x_nm"], p_minus.iloc[0]["pred_y_nm"]],
                        dtype=float,
                    )
                    difference = float(np.max(np.abs(pred_plus - pred_minus)))
                    if difference > 1.0e-12:
                        continue
                    max_x_error = float(
                        max(
                            abs(pred_plus[0] - true_plus[0]),
                            abs(pred_minus[0] - true_minus[0]),
                        )
                    )
                    max_xy_error = float(
                        max(
                            np.linalg.norm(pred_plus - true_plus),
                            np.linalg.norm(pred_minus - true_minus),
                        )
                    )
                    shared_checks.append(
                        {
                            "model_name": model_name,
                            "track": track,
                            "max_endpoint_x_error_nm": max_x_error,
                            "max_endpoint_xy_error_nm": max_xy_error,
                            "passes_half_separation_bound": bool(
                                max_x_error >= half - 1.0e-9
                            ),
                        }
                    )
                groups.append(
                    {
                        "group_id": group_id,
                        "observed_true_endpoint_x_separation_nm": observed_x_separation,
                        "observed_true_endpoint_xy_separation_nm": observed_xy_separation,
                        "theoretical_endpoint_x_separation_nm": float(separation),
                        "absolute_x_separation_error_nm": float(
                            abs(observed_x_separation - separation)
                        ),
                        "half_separation_nm": float(half),
                        "shared_prediction_checks": shared_checks,
                        "all_shared_predictions_pass": (
                            bool(all(c["passes_half_separation_bound"] for c in shared_checks))
                            if shared_checks
                            else None
                        ),
                    }
                )
            results[key] = {
                "available": True,
                "B_x_frame_nm_per_K": b_xf,
                "tau_frame_s": tau,
                "a_K": float(self.config.paired_a_K),
                "L_s": float(self.config.paired_L_s),
                "frame_time_s": float(self.config.frame_time_s),
                "theoretical_endpoint_separation_nm": float(separation),
                "theoretical_half_separation_nm": float(half),
                "reported_reference_value_nm": 1.1317328827798259
                if key == "nominal_control"
                else None,
                "groups": groups,
            }
        (self.results_dir / "paired_analysis.json").write_text(
            json.dumps(_jsonable(results), indent=2) + "\n", encoding="utf-8"
        )

    def _write_figures(self) -> dict[str, Any]:
        from .phase3_visualization import make_phase3a_figures

        return make_phase3a_figures(
            self.results_dir,
            self.project_root,
            runner=self,
        )

    def _write_run_manifest(self) -> None:
        manifest = {
            "phase": "3A",
            "mode": self.mode_name,
            "stage": "3a",
            "status": "executed",
            "results_directory": str(self.results_dir.relative_to(self.project_root)),
            "started_unix_s": float(self._start_unix_s),
            "runtime_s": float(time.perf_counter() - self._start_time),
            "sealed_final_protocols_executed": False,
            "legacy_results_modified": False,
            "neural_networks_trained": False,
            "notes": (
                "Phase 3B/3C were not executed. The final confirmation protocols were "
                "hashed and left sealed."
            ),
        }
        (self.results_dir / "phase3a_run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        # Top-level Phase 3 summary pointer.
        pointer = {
            "phase3a_completed": True,
            "phase3b_executed": False,
            "phase3c_executed": False,
            "results_dir": str(self.results_dir.relative_to(self.project_root)),
            "sealed_protocols": "configs/phase3_sealed_protocols.yaml",
        }
        (self.project_root / "results" / "phase3" / "phase3_status.json").write_text(
            json.dumps(pointer, indent=2) + "\n", encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        self._write_environment_and_config()
        self._write_frozen_models()
        self._fit_calibration_models()
        self._write_calibration_fits()
        self._build_eval_runs()
        all_metrics: list[dict[str, Any]] = []
        all_predictions: list[dict[str, Any]] = []
        for spec in self.run_specs:
            metrics, predictions = self._evaluate_run(spec)
            all_metrics.extend(metrics)
            all_predictions.extend(predictions)
        self._write_tables(all_metrics, all_predictions)
        metrics_df = pd.DataFrame(all_metrics)
        if self.prior_sensitivity_rows:
            pd.DataFrame(self.prior_sensitivity_rows).to_csv(
                self.results_dir / "observer_prior_sensitivity.csv", index=False
            )
        self._write_comparisons(metrics_df)
        self._variability_summary(metrics_df)
        self._write_split_manifest(metrics_df)
        self._write_replication_plan(metrics_df)
        self._audit_phase2_baseline()
        self._audit_phase2_coverage()
        self._write_paired_analysis(pd.DataFrame(all_predictions))
        self._write_figures()
        self._write_run_manifest()
        # Save a small case index without ground-truth arrays.
        cases = pd.DataFrame(
            [
                {
                    "group_id": spec.group_id,
                    "run_id": spec.run_id,
                    "scenario": spec.scenario,
                    "protocol_name": spec.protocol_name,
                    "strength_name": spec.strength_name,
                    "strength_1_per_K": spec.strength_value,
                    "member": spec.member,
                    "instrument_id": spec.instrument_id,
                    "noise_scale": spec.noise_scale,
                    "temperature_seed": spec.seeds["temperature"],
                    "dense_xy_seed": spec.seeds["dense"],
                    "sparse_xy_seed": spec.seeds["sparse"],
                }
                for spec in self.run_specs
            ]
        )
        cases.to_csv(self.results_dir / "run_cases.csv", index=False)
        return {
            "results_dir": str(self.results_dir),
            "n_cases": cases.shape[0],
            "n_metric_rows": len(all_metrics),
            "n_prediction_rows": len(all_predictions),
        }
