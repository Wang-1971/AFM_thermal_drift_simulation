"""Phase 2 orchestration: audit, inverse modelling, validation, and design.

The runner preserves the Phase 1 implementation and writes every Phase 2
product below ``results/phase2``.  Calibration functions receive observations,
protocols, and known measurement standard deviations only.  Hidden synthetic
ground truth is retained separately for evaluation.
"""

from __future__ import annotations

import json
import platform
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from .configuration import (
    load_instrument_configs,
    load_scan_config,
    load_temperature_program,
    write_yaml,
)
from .coupling_identification import (
    CouplingIdentificationConfig,
    FeatureTrajectory,
    _assemble_design_and_response,
    estimate_coupling,
    feature_trajectory_from_thermal,
)
from .drift_model import AXIS_NAMES, DriftModelConfig, compute_drift
from .evaluation import flatten_metrics
from .experimental_data import data_mode_capabilities
from .experimental_design import (
    DesignAnalysisConfig,
    analyze_protocol_candidates,
    axis_availability_sweep,
    noise_level_sweep,
    sampling_rate_sweep,
)
from .export import write_json
from .identifiability import (
    IdentifiabilityConfig,
    Parameterization,
    build_parameterization,
    build_structural_identifiability_report,
    fisher_analysis,
    profile_likelihood,
)
from .joint_calibration import (
    JointCalibrationConfig,
    calibrate_jointly,
)
from .observability import (
    ObservabilityConfig,
    analyze_all_sensor_subsets,
    analyze_bidirectional_network_observability,
    analyze_named_configurations,
    holder_only_unobservability_report,
)
from .observation_model import ObservationDataset, TemperatureObservation
from .phase2_evaluation import (
    compare_model_to_truth,
    simulate_network_model,
    simulate_phase1_model,
)
from .phase2_protocols import PiecewiseLinearProgram, load_phase2_protocols_yaml
from .pipeline import run_protocol_comparison, run_protocol
from .raster_scan import ScanConfig, simulate_raster_scan
from .reference_surface import build_synthetic_reference_surface
from .state_space import (
    equivalence_to_phase1,
    feature_matrix,
    simulate_thermal_state_space,
    thermal_state_space_matrices,
)
from .synthetic_benchmark import (
    MISMATCH_MECHANISMS,
    SyntheticBenchmarkConfig,
    build_synthetic_benchmark,
    export_synthetic_benchmark,
)
from .thermal_identification import (
    ThermalIdentificationConfig,
    hidden_state_holder_output_sensitivity,
    identify_holder_time_constants,
)
from .thermal_model import ThermalConfig
from .thermal_network import build_bidirectional_network, simulate_network
from .uncertainty import UncertaintyConfig, run_uncertainty_analysis


class Phase2Runner:
    """Stateful runner that can execute Phase 2 stages independently or in full."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        lightweight: bool = False,
        stage: str = "all",
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.config_dir = self.project_root / "configs"
        self.results_dir = self.project_root / "results" / "phase2"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.lightweight = bool(lightweight)
        self.stage = stage
        self.instrument = load_instrument_configs(self.config_dir / "instrument.yaml")
        self.scan = load_scan_config(self.config_dir / "scan.yaml")
        self.phase1_protocols = {
            "fast_heating": load_temperature_program(self.config_dir / "fast_heating.yaml"),
            "slow_heating": load_temperature_program(self.config_dir / "slow_heating.yaml"),
        }
        self._config_payloads: dict[str, dict[str, Any]] = {}
        self._load_phase2_configs()
        self.protocols, self.protocol_splits = load_phase2_protocols_yaml(
            self.config_dir / "phase2_protocols.yaml"
        )
        self._surface = None
        self._benchmark = None
        self._stage_done: set[str] = set()
        self.artifacts: dict[str, Any] = {}
        self._ensure_config_snapshots()
        if lightweight:
            self._apply_lightweight_overrides()

    # ------------------------------------------------------------------
    # Configuration and convenience properties
    # ------------------------------------------------------------------
    def _load_phase2_configs(self) -> None:
        for name in (
            "phase2_protocols",
            "phase2_observations",
            "phase2_calibration",
            "phase2_uncertainty",
        ):
            with (self.config_dir / f"{name}.yaml").open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
            self._config_payloads[name] = data or {}
        self.observation_settings = self._config_payloads["phase2_observations"]
        self.calibration_settings = self._config_payloads["phase2_calibration"]
        self.uncertainty_settings = self._config_payloads["phase2_uncertainty"]

    def _apply_lightweight_overrides(self) -> None:
        # The lightweight mode reduces ensemble sizes and optional large
        # calibration sweeps but leaves the physical model and protocol splits
        # unchanged.  The default entry point uses the full configuration.
        import copy

        self.uncertainty_settings = copy.deepcopy(self.uncertainty_settings)
        self.uncertainty_settings.update(
            {
                "n_parameter_realizations": min(
                    int(self.uncertainty_settings.get("n_parameter_realizations", 12)), 6
                ),
                "n_initial_state_realizations": 2,
                "n_bootstrap": 2,
                "n_coverage_replicates": 30,
            }
        )
        self.calibration_settings = copy.deepcopy(self.calibration_settings)
        self.calibration_settings["benchmark"]["n_instruments"] = 1
        self.calibration_settings["benchmark"]["mismatch_mechanisms"] = [
            "nonthermal_drift",
            "temperature_dependent_coupling",
        ]
        self.calibration_settings["thermal_identification"]["start_factors"] = [1.0]
        self.calibration_settings["joint_calibration"]["start_factors"] = [1.0]
        self.calibration_settings["joint_calibration"]["max_nfev_varpro"] = 40
        self.calibration_settings["joint_calibration"]["max_nfev_joint"] = 30

    def _ensure_config_snapshots(self) -> None:
        snapshot_dir = self.results_dir / "config_snapshots"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        for source in self.config_dir.glob("*.yaml"):
            shutil.copy2(source, snapshot_dir / source.name)

    @property
    def surface(self):
        if self._surface is None:
            self._surface = build_synthetic_reference_surface(
                self.instrument.reference_surface
            )
        return self._surface

    @property
    def benchmark(self):
        if self._benchmark is None:
            self._ensure_benchmark()
        return self._benchmark

    @property
    def primary_id(self) -> str:
        return str(self.calibration_settings["benchmark"]["primary_instrument_id"])

    @property
    def calibration_protocol_names(self) -> tuple[str, ...]:
        return tuple(self.protocol_splits["calibration"])

    @property
    def validation_protocol_names(self) -> tuple[str, ...]:
        return tuple(self.protocol_splits["validation"])

    @property
    def test_protocol_names(self) -> tuple[str, ...]:
        return tuple(self.protocol_splits["test"])

    def _benchmark_config(self) -> SyntheticBenchmarkConfig:
        bench = self.calibration_settings["benchmark"]
        obs = self.observation_settings
        noise_levels = tuple(
            (str(label), float(scale)) for label, scale in bench["noise_levels"].items()
        )
        return SyntheticBenchmarkConfig(
            random_seed=int(bench["random_seed"]),
            calibration_protocols=self.calibration_protocol_names,
            validation_protocols=self.validation_protocol_names,
            test_protocols=self.test_protocol_names,
            n_instruments=int(bench["n_instruments"]),
            primary_instrument_id=self.primary_id,
            perturb_hidden_in_nuisance_instruments=bool(
                bench["perturb_hidden_in_nuisance_instruments"]
            ),
            tau_holder_multiplier_range=tuple(
                float(v) for v in bench["tau_holder_multiplier_range"]
            ),
            coupling_multiplier_range=tuple(
                float(v) for v in bench["coupling_multiplier_range"]
            ),
            tau_hidden_multiplier_range=tuple(
                float(v) for v in bench["tau_hidden_multiplier_range"]
            ),
            gain_multiplier_range=tuple(float(v) for v in bench["gain_multiplier_range"]),
            temperature_noise_std_C=float(obs["sensors"]["noise_std_C"]),
            drift_noise_std_nm=tuple(
                float(v) for v in obs["drift"]["noise_std_nm"]
            ),
            noise_levels=noise_levels,
            mismatch_mechanisms=tuple(bench["mismatch_mechanisms"]),
            output_interval_s=float(obs.get("sampling_interval_s", 1.0)),
        )

    def _ensure_benchmark(self) -> None:
        if self._benchmark is not None:
            return
        config = self._benchmark_config()
        self._benchmark = build_synthetic_benchmark(
            config, self.instrument, protocols=self.protocols
        )

    def _ensure_surface(self) -> None:
        _ = self.surface

    def _write_json(self, path: str | Path, payload: Any) -> None:
        write_json(payload, self.results_dir / path)

    def _save_npz(self, path: str | Path, **arrays: Any) -> None:
        target = self.results_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)

    def _temperature_observations(
        self,
        *,
        category: str = "matched",
        noise_label: str = "nominal",
        split: str = "calibration",
    ) -> tuple[list[TemperatureObservation], list[str]]:
        data = self.benchmark.observations_for(
            self.primary_id, split, category=category, noise_label=noise_label
        )
        observations = [obs.temperature for _, obs in data if obs.temperature is not None]
        names = [name for name, obs in data if obs.temperature is not None]
        return observations, names

    def _calibration_datasets(
        self, *, category: str = "matched", noise_label: str = "nominal"
    ) -> tuple[list[ObservationDataset], list[str]]:
        data = self.benchmark.observations_for(
            self.primary_id, "calibration", category=category, noise_label=noise_label
        )
        return [obs for _, obs in data], [name for name, _ in data]

    def _features_for_protocols(
        self, thermal_config: ThermalConfig, protocol_names: Sequence[str]
    ) -> dict[str, FeatureTrajectory]:
        features: dict[str, FeatureTrajectory] = {}
        for name in protocol_names:
            result = simulate_thermal_state_space(
                self.protocols[name],
                thermal_config,
                output_times_s=np.asarray(self.protocols[name].time_grid(), dtype=float),
            )
            features[name] = feature_trajectory_from_thermal(result)
        return features

    # ------------------------------------------------------------------
    # Stage: audit
    # ------------------------------------------------------------------
    def run_audit(self) -> dict[str, Any]:
        from .pipeline import run_protocol_comparison

        self._ensure_surface()
        folder = self.results_dir / "audit"
        folder.mkdir(parents=True, exist_ok=True)
        fast_run, slow_run = run_protocol_comparison(
            self.phase1_protocols["fast_heating"],
            self.phase1_protocols["slow_heating"],
            self.instrument,
            self.scan,
            reference_surface=self.surface,
        )
        # Compare against the original Phase 1 exports without overwriting them.
        comparisons: dict[str, Any] = {}
        max_differences: dict[str, float] = {}
        all_match = True
        for key, run in (("fast_heating", fast_run), ("slow_heating", slow_run)):
            reference_path = self.project_root / "results" / key / "metrics.json"
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
            reproduced_flat = flatten_metrics(run.metrics)
            reference_flat = flatten_metrics(reference)
            differences: dict[str, Any] = {}
            local_max = 0.0
            for metric, ref_value in reference_flat.items():
                if metric not in reproduced_flat:
                    differences[metric] = {"reported": ref_value, "reproduced": "<missing>"}
                    continue
                new_value = reproduced_flat[metric]
                if isinstance(ref_value, (int, float)) and isinstance(new_value, (int, float)):
                    diff = abs(float(new_value) - float(ref_value))
                    local_max = max(local_max, diff)
                    if not np.isclose(float(new_value), float(ref_value), rtol=1.0e-9, atol=1.0e-10):
                        differences[metric] = {
                            "reported": ref_value,
                            "reproduced": new_value,
                            "absolute_difference": diff,
                        }
            comparisons[key] = {
                "reference_metrics_file": str(reference_path.relative_to(self.project_root)),
                "n_reference_scalar_metrics": len(reference_flat),
                "n_mismatched_metrics": len(differences),
                "mismatches": differences,
                "max_abs_difference": local_max,
            }
            max_differences[key] = local_max
            all_match = all_match and not differences
        audit = {
            "scope": (
                "Phase 1 baseline reproduction and repository audit. Synthetic model "
                "outputs only; no experimental validation."
            ),
            "phase1_reproduction": comparisons,
            "all_reported_scalar_metrics_reproduced": bool(all_match),
            "max_abs_difference_by_protocol": max_differences,
            "added_phase2_modules": [
                "state_space",
                "experimental_data",
                "observation_model",
                "synthetic_benchmark",
                "thermal_identification",
                "coupling_identification",
                "joint_calibration",
                "identifiability",
                "observability",
                "uncertainty",
                "experimental_design",
                "phase2_evaluation",
                "phase2_visualization",
                "thermal_network",
            ],
            "phase1_preserved": {
                "configs": True,
                "results": True,
                "notebook": True,
                "tests": True,
                "implementation": True,
            },
            "existing_result_dirs": sorted(
                p.name for p in (self.project_root / "results").iterdir() if p.is_dir()
            ),
            "future_hidden_truth_policy": (
                "The synthetic benchmark writes observations and ground truth to "
                "separate files. Calibration routines receive only ObservationDataset "
                "objects, not SyntheticRun.truth."
            ),
        }
        self._write_json("audit/phase1_baseline_audit.json", audit)
        self._write_json(
            "audit/reproduced_phase1_metrics.json",
            {
                name: run.metrics
                for name, run in (("fast_heating", fast_run), ("slow_heating", slow_run))
            },
        )
        self.artifacts["audit"] = audit
        self._stage_done.add("audit")
        return audit

    # ------------------------------------------------------------------
    # Stage: state-space verification
    # ------------------------------------------------------------------
    def run_state_space(self) -> dict[str, Any]:
        equivalence = {
            name: equivalence_to_phase1(program, self.instrument.thermal)
            for name, program in self.phase1_protocols.items()
        }
        a, g = thermal_state_space_matrices(self.instrument.thermal)
        m = feature_matrix()
        # Complete operators for the nominal instrument.
        model = {
            "A": a,
            "G": g,
            "M": m,
            "C_T": np.eye(6)[:4, :],
            "B_nominal": self.instrument.thermo_mechanical.matrix,
            "C_d_all": self.instrument.thermo_mechanical.matrix @ m,
        }
        state_space_dir = self.results_dir / "state_space"
        state_space_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(state_space_dir / "nominal_operators.npz", **model)
        report = {
            "equivalence": equivalence,
            "definition": (
                "x=[delta_T_holder1..4, delta_T_frame, delta_T_scanner]; "
                "dx/dt=Ax+Gu, u=T_stage-T_ambient; "
                "y_T=T_ambient+C_T x+b_T+eps; theta=Mx; d=B theta; "
                "y_d=S_d d+b_d+eps. The explicit T_ambient term preserves the "
                "Phase 1 absolute-temperature sensor convention; it can be "
                "absorbed into b_T, which is the formal affine-offset convention."
            ),
            "phase1_convention_difference": (
                "The Phase 1 virtual sensors measure absolute holder temperature, "
                "not temperature excursion. The formal brief writes y_T=C_Tx+b_T+eps "
                "with x a temperature excursion; this audit keeps the verified Phase 1 "
                "convention by adding the known ambient offset explicitly."
            ),
            "units": {
                "thermal_state": "K or degrees C (temperature excursion)",
                "stage_input": "K or degrees C",
                "time": "s",
                "thermal_time_constants": "s",
                "gains": "dimensionless",
                "M": "dimensionless mapping to K features",
                "B": "nm/K",
                "drift": "nm",
            },
            "initial_conditions": "x(0)=0 for the documented ambient initialization",
            "coordinate_conventions": {
                "x": "east / nominal fast axis, positive tip-relative sample displacement",
                "y": "north / nominal slow axis",
                "z": "apparent-height channel in nm; positive d_z adds apparent height",
            },
            "assumptions": [
                "linear lumped reduced-order thermal model",
                "constant ambient temperature",
                "temperature-independent coupling for the baseline six-state model",
                "hidden frame/scanner states driven by holder mean with no feedback in baseline",
                "dissipative hidden states with gains in [0,1]",
            ],
        }
        self._write_json("state_space/equivalence.json", report)
        self.artifacts["state_space"] = report
        self._stage_done.add("state_space")
        return report

    # ------------------------------------------------------------------
    # Stage: synthetic benchmark
    # ------------------------------------------------------------------
    def run_benchmark(self) -> dict[str, Any]:
        self._ensure_benchmark()
        folder = self.results_dir / "synthetic_benchmark"
        manifest = export_synthetic_benchmark(self.benchmark, folder)
        status = {
            "mode_A_synthetic_calibration": "complete",
            "mode_B_experimental_calibration": "pending real data",
            "mode_C_drift_only_analysis": "pending real data",
            "capabilities": data_mode_capabilities(),
        }
        self._write_json("synthetic_benchmark/data_mode_status.json", status)
        self.artifacts["benchmark_manifest"] = manifest
        self._stage_done.add("benchmark")
        return manifest

    # ------------------------------------------------------------------
    # Stage: structural identifiability and observability
    # ------------------------------------------------------------------
    def run_identifiability(self) -> dict[str, Any]:
        self._ensure_benchmark()
        primary = self.benchmark.instruments[self.primary_id]
        calibration = self._calibration_datasets()[0]
        cal_names = self._calibration_datasets()[1]
        structural = build_structural_identifiability_report(
            calibration,
            cal_names,
            self.protocols,
            primary.thermal,
            primary.coupling_matrix_nm_per_K,
            sensor_bias_C=np.zeros(4),
            protocol_for_symmetry=self.protocols["P1"],
        )
        structural_folder = self.results_dir / "identifiability"
        structural_folder.mkdir(parents=True, exist_ok=True)
        self._write_json(
            "identifiability/structural_report.json",
            {
                "temperature_only": structural["temperature_only_structural"].to_dict(),
                "joint": structural["joint_structural"].to_dict(),
                "symmetry_checks": structural["symmetry_checks"],
                "notes": structural["notes"],
            },
        )
        for label, result in (
            ("temperature_only", structural["temperature_only_structural"]),
            ("joint", structural["joint_structural"]),
        ):
            np.savez_compressed(
                structural_folder / f"structural_{label}_matrices.npz",
                jacobian=result.jacobian,
                fisher=result.fisher,
                singular_values=result.singular_values,
                null_space=np.asarray(result.null_space) if result.null_space else np.empty((0, len(result.parameter_names))),
            )
            pd.DataFrame(
                {
                    "parameter": result.parameter_names,
                    "kind": result.parameterization.kinds,
                    "physical_value": result.physical_values,
                    "classification": result.classifications,
                    "column_norm": result.column_norms,
                    "null_coherence": result.null_coherence,
                }
            ).to_csv(
                structural_folder / f"structural_{label}_classification.csv",
                index=False,
            )
        obs_config = ObservabilityConfig(
            horizon_s=float(self.calibration_settings["observability"]["horizon_s"]),
            temperature_noise_std_C=float(
                self.calibration_settings["observability"]["temperature_noise_std_C"]
            ),
            drift_noise_std_nm=tuple(
                float(v) for v in self.calibration_settings["observability"]["drift_noise_std_nm"]
            ),
        )
        observability_folder = self.results_dir / "observability"
        observability_folder.mkdir(parents=True, exist_ok=True)
        named = analyze_named_configurations(
            self.protocols["P1"],
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            config=obs_config,
        )
        subsets = analyze_all_sensor_subsets(
            self.protocols["P1"],
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            config=obs_config,
        )
        hidden = holder_only_unobservability_report(
            self.protocols["P1"],
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            config=obs_config,
        )
        alternative = analyze_bidirectional_network_observability(
            self.protocols["P1"],
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            holder_neighbour_coupling_fraction=float(
                self.calibration_settings["observability"][
                    "holder_neighbour_coupling_fraction"
                ]
            ),
            config=obs_config,
        )
        self._write_json(
            "observability/named_configurations.json",
            {key: value.to_dict() for key, value in named.items()},
        )
        subset_rows = []
        for result in subsets:
            subset_rows.append(
                {
                    "label": result.label,
                    "sensor_indices": list(result.sensor_indices),
                    "drift_axes": list(result.drift_axes),
                    "rank": result.rank,
                    "condition_number": result.condition_number,
                    "effective_observable_dimension": result.effective_observable_dimension,
                    "smallest_gramian_eigenvalue": float(result.gramian_eigenvalues[-1]),
                    "noise_amplification": result.noise_amplification,
                    "hidden_column_norm": result.hidden_column_norm,
                }
            )
        pd.DataFrame(subset_rows).to_csv(
            observability_folder / "all_sensor_subsets_spectral.csv", index=False
        )
        self._write_json("observability/hidden_state_unobservability.json", hidden)
        self._write_json("observability/bidirectional_network.json", alternative)
        np.savez_compressed(
            observability_folder / "named_configurations_operators.npz",
            **{
                f"{key}_O": value.observability_matrix
                for key, value in named.items()
            },
            **{
                f"{key}_gramian": value.gramian
                for key, value in named.items()
            },
        )
        self.artifacts["structural"] = structural
        self.artifacts["observability_named"] = named
        self.artifacts["observability_subsets"] = subsets
        self._stage_done.add("identifiability")
        return {
            "structural_rank_joint": structural["joint_structural"].rank,
            "structural_rank_temperature_only": structural[
                "temperature_only_structural"
            ].rank,
            "observability": {key: value.rank for key, value in named.items()},
        }

    # ------------------------------------------------------------------
    # Stage: thermal identification
    # ------------------------------------------------------------------
    def run_thermal_identification(self) -> dict[str, Any]:
        self._ensure_benchmark()
        calibration, cal_names = self._calibration_datasets()
        temp_obs = [obs.temperature for obs in calibration]
        cfg_dict = self.calibration_settings["thermal_identification"]
        thermal_cfg = ThermalIdentificationConfig(
            start_factors=tuple(float(v) for v in cfg_dict["start_factors"]),
            tau_bounds_factor=tuple(float(v) for v in cfg_dict["tau_bounds_factor"]),
            max_nfev=int(cfg_dict["max_nfev"]),
            ftol=float(cfg_dict["ftol"]),
            xtol=float(cfg_dict["xtol"]),
            gtol=float(cfg_dict["gtol"]),
        )
        fit = identify_holder_time_constants(
            temp_obs,
            cal_names,
            self.protocols,
            self.instrument.thermal,
            config=thermal_cfg,
        )
        primary = self.benchmark.instruments[self.primary_id]
        folder = self.results_dir / "calibration"
        folder.mkdir(parents=True, exist_ok=True)
        self._write_json("calibration/thermal_identification.json", fit.to_dict())
        np.savez_compressed(
            folder / "thermal_residuals.npz",
            residuals_C=fit.residuals_C,
        )
        rows = []
        for i in range(4):
            rows.append(
                {
                    "parameter": f"tau_holder_{i + 1}",
                    "ground_truth_s": float(primary.thermal.tau_holder_s[i]),
                    "initial_s": float(self.instrument.thermal.tau_holder_s[i]),
                    "estimated_s": float(fit.tau_hat_s[i]),
                    "relative_error": float(
                        (fit.tau_hat_s[i] - primary.thermal.tau_holder_s[i])
                        / primary.thermal.tau_holder_s[i]
                    ),
                    "ci95_low_s": None if fit.confidence_interval_95_s[i] is None else fit.confidence_interval_95_s[i][0],
                    "ci95_high_s": None if fit.confidence_interval_95_s[i] is None else fit.confidence_interval_95_s[i][1],
                    "identified": i in fit.active_tau_indices,
                }
            )
        for index, name in ((4, "tau_frame"), (5, "tau_scanner")):
            rows.append(
                {
                    "parameter": name,
                    "ground_truth_s": float(
                        primary.thermal.tau_frame_s if index == 4 else primary.thermal.tau_scanner_s
                    ),
                    "initial_s": float(
                        self.instrument.thermal.tau_frame_s if index == 4 else self.instrument.thermal.tau_scanner_s
                    ),
                    "estimated_s": None,
                    "relative_error": None,
                    "ci95_low_s": None,
                    "ci95_high_s": None,
                    "identified": False,
                }
            )
        pd.DataFrame(rows).to_csv(
            folder / "thermal_parameter_recovery.csv", index=False
        )
        hidden_check = hidden_state_holder_output_sensitivity(
            self.protocols["P1"], self.instrument.thermal
        )
        self._write_json(
            "calibration/hidden_state_holder_limitation.json", hidden_check
        )
        # Noise sensitivity: low / nominal / high primary runs.
        noise_rows = []
        for noise_label, _ in self.benchmark.config.noise_levels:
            observations = self.benchmark.observations_for(
                self.primary_id, "calibration", category="matched", noise_label=noise_label
            )
            noise_obs = [obs.temperature for _, obs in observations]
            noise_names = [name for name, _ in observations]
            if noise_label == "nominal":
                noise_fit = fit
            else:
                noise_fit = identify_holder_time_constants(
                    noise_obs,
                    noise_names,
                    self.protocols,
                    self.instrument.thermal,
                    config=ThermalIdentificationConfig(
                        start_factors=(1.0,),
                        tau_bounds_factor=thermal_cfg.tau_bounds_factor,
                        max_nfev=thermal_cfg.max_nfev,
                    ),
                )
            noise_rows.append(
                {
                    "noise_label": noise_label,
                    "noise_scale": self.benchmark.config.noise_scale(noise_label),
                    **{f"tau_holder_{i + 1}_s": float(noise_fit.tau_hat_s[i]) for i in range(4)},
                    "success": bool(noise_fit.success),
                    "temperature_rmse_C": noise_fit.residual_statistics.get("rms_C"),
                }
            )
        pd.DataFrame(noise_rows).to_csv(
            folder / "thermal_noise_sensitivity.csv", index=False
        )
        self.artifacts["thermal_fit"] = fit
        self.artifacts["thermal_calibration_observations"] = calibration
        self._stage_done.add("thermal_identification")
        return fit.to_dict()

    # ------------------------------------------------------------------
    # Stage: coupling identification
    # ------------------------------------------------------------------
    def run_coupling_identification(self) -> dict[str, Any]:
        self._ensure_benchmark()
        if "thermal_fit" not in self.artifacts:
            self.run_thermal_identification()
        thermal_fit = self.artifacts["thermal_fit"]
        thermal_config = thermal_fit.fitted_thermal_config
        calibration, cal_names = self._calibration_datasets()
        drift_obs = [obs.drift for obs in calibration if obs.drift is not None]
        features = self._features_for_protocols(thermal_config, cal_names)
        cfg_dict = self.calibration_settings["coupling_identification"]
        main_cfg = CouplingIdentificationConfig(
            method=str(cfg_dict["method"]),
            ridge_alpha=float(cfg_dict["ridge_alpha"]),
            bounds_nm_per_K=tuple(float(v) for v in cfg_dict["bounds_nm_per_K"]),
            covariance_mode=str(cfg_dict["covariance_mode"]),
        )
        estimate = estimate_coupling(
            drift_obs, cal_names, features, config=main_cfg
        )
        folder = self.results_dir / "calibration"
        folder.mkdir(parents=True, exist_ok=True)
        self._write_json("calibration/coupling_identification.json", estimate.to_dict())
        np.savez_compressed(
            folder / "coupling_estimate.npz",
            coupling_nm_per_K=estimate.coupling_nm_per_K,
            coupling_std_nm_per_K=np.nan if estimate.coupling_std_nm_per_K is None else estimate.coupling_std_nm_per_K,
            coupling_ground_truth=self.benchmark.instruments[self.primary_id].coupling_matrix_nm_per_K,
        )
        primary = self.benchmark.instruments[self.primary_id]
        comparison_rows = []
        for method in ("ols", "wls", "ridge", "constrained"):
            comparison_rows.append(
                {
                    "method": method,
                    **self._coupling_error_summary(
                        estimate if method == str(cfg_dict["method"]) else estimate_coupling(
                            drift_obs,
                            cal_names,
                            features,
                            config=CouplingIdentificationConfig(
                                method=method,
                                ridge_alpha=float(cfg_dict["ridge_alpha"]),
                                bounds_nm_per_K=tuple(float(v) for v in cfg_dict["bounds_nm_per_K"]),
                            ),
                        ),
                        primary.coupling_matrix_nm_per_K,
                    ),
                }
            )
        pd.DataFrame(comparison_rows).to_csv(
            folder / "coupling_method_comparison.csv", index=False
        )
        ridge_rows = []
        for alpha in (1.0e-6, 1.0e-4, 1.0e-2, 1.0, 100.0):
            ridge = estimate_coupling(
                drift_obs,
                cal_names,
                features,
                config=CouplingIdentificationConfig(method="ridge", ridge_alpha=alpha),
            )
            ridge_rows.append(
                {
                    "ridge_alpha": alpha,
                    **self._coupling_error_summary(ridge, primary.coupling_matrix_nm_per_K),
                }
            )
        pd.DataFrame(ridge_rows).to_csv(
            folder / "coupling_ridge_dependence.csv", index=False
        )
        # Excitation comparison uses the known true thermal features to isolate
        # coupling identifiability from thermal-parameter error.
        true_thermal = primary.thermal
        true_features = self._features_for_protocols(true_thermal, cal_names)
        true_drift = {
            name: obs.drift for name, obs in zip(cal_names, calibration) if obs.drift is not None
        }
        excitation_groups = {
            "P1_single": ("P1",),
            "P2_single": ("P2",),
            "P3_single": ("P3",),
            "P6_single": ("P6",),
            "P1_P2_multiple_rates": ("P1", "P2"),
            "P1_P3_different_peak_hold": ("P1", "P3"),
            "P6_multistep": ("P6",),
            "all_calibration": tuple(cal_names),
        }
        validation_name = self.validation_protocol_names[0]
        validation_truth = self.benchmark.get(
            self.primary_id, validation_name, category="matched", noise_label="nominal"
        ).truth
        validation_thermal_true = simulate_thermal_state_space(
            self.protocols[validation_name], true_thermal
        )
        excitation_rows = []
        for label, group_names in excitation_groups.items():
            group_obs = [true_drift[name] for name in group_names if name in true_drift]
            group_features = {name: true_features[name] for name in group_names}
            group_names_used = [name for name in group_names if name in true_drift]
            group_est = estimate_coupling(
                group_obs,
                group_names_used,
                group_features,
                config=CouplingIdentificationConfig(method="wls"),
            )
            predicted = compute_drift(
                validation_thermal_true,
                DriftModelConfig(
                    tuple(tuple(float(v) for v in row) for row in group_est.coupling_nm_per_K)
                ),
            )
            error = predicted.displacement_nm - validation_truth.drift_nm
            excitation_rows.append(
                {
                    "group": label,
                    "protocols": group_names_used,
                    "n_observations": group_est.n_rows_by_axis,
                    "rank_x": group_est.rank_by_axis.get("x"),
                    "condition_x": group_est.condition_number_by_axis.get("x"),
                    "B_rmse_nm_per_K": float(
                        np.sqrt(
                            np.mean(
                                (group_est.coupling_nm_per_K - primary.coupling_matrix_nm_per_K) ** 2
                            )
                        )
                    ),
                    "validation_drift_rmse_x_nm": float(np.sqrt(np.mean(error[:, 0] ** 2))),
                    "validation_drift_rmse_y_nm": float(np.sqrt(np.mean(error[:, 1] ** 2))),
                    "validation_drift_rmse_z_nm": float(np.sqrt(np.mean(error[:, 2] ** 2))),
                }
            )
        pd.DataFrame(excitation_rows).to_csv(
            folder / "coupling_excitation_comparison.csv", index=False
        )
        # X/Y-only support demonstration.
        xy_obs = []
        for obs in drift_obs:
            values = obs.values_nm[:, :2]
            sigma = obs.sigma_nm[:, :2]
            mask = obs.mask[:, :2]
            from .observation_model import DriftObservation

            xy_obs.append(
                DriftObservation(
                    time_s=obs.time_s,
                    axes=("x", "y"),
                    values_nm=values,
                    sigma_nm=sigma,
                    mask=mask,
                    bias_nm=obs.bias_nm[:2],
                    reference_time_s=obs.reference_time_s,
                    mode=obs.mode,
                    frame_start_time_s=obs.frame_start_time_s,
                    frame_end_time_s=obs.frame_end_time_s,
                )
            )
        xy_est = estimate_coupling(
            xy_obs,
            cal_names,
            features,
            config=CouplingIdentificationConfig(method="wls"),
        )
        self._write_json(
            "calibration/coupling_xy_only.json",
            {
                "estimate": xy_est.to_dict(),
                "unobserved_axes": list(xy_est.unobserved_axes),
                "z_row_is_nan": bool(np.isnan(xy_est.coupling_nm_per_K[2, :]).all()),
            },
        )
        self.artifacts["coupling_estimate"] = estimate
        self.artifacts["coupling_xy_estimate"] = xy_est
        self._stage_done.add("coupling_identification")
        return estimate.to_dict()

    @staticmethod
    def _coupling_error_summary(estimate: Any, truth: np.ndarray) -> dict[str, Any]:
        error = estimate.coupling_nm_per_K - truth
        finite = np.isfinite(error)
        return {
            "rank": estimate.rank_by_axis,
            "condition_number": estimate.condition_number_by_axis,
            "rmse_nm_per_K": float(np.sqrt(np.mean(error[finite] ** 2))) if np.any(finite) else None,
            "rmse_x_nm_per_K": float(np.sqrt(np.mean(error[0, :] ** 2))) if np.isfinite(error[0, :]).any() else None,
            "rmse_y_nm_per_K": float(np.sqrt(np.mean(error[1, :] ** 2))) if np.isfinite(error[1, :]).any() else None,
            "rmse_z_nm_per_K": float(np.sqrt(np.mean(error[2, :] ** 2))) if np.isfinite(error[2, :]).any() else None,
            "observed_axes": list(estimate.estimated_axes),
        }

    # ------------------------------------------------------------------
    # Stage: joint calibration
    # ------------------------------------------------------------------
    def run_joint_calibration(self) -> dict[str, Any]:
        self._ensure_benchmark()
        calibration, cal_names = self._calibration_datasets()
        joint_dict = self.calibration_settings["joint_calibration"]
        base_cfg = JointCalibrationConfig(
            lambda_d=float(joint_dict["lambda_d"]),
            lambda_r=float(joint_dict["lambda_r"]),
            regularization_scale_nm_per_K=float(joint_dict["regularization_scale_nm_per_K"]),
            estimate_hidden_time_constants=bool(joint_dict["estimate_hidden_time_constants"]),
            start_factors=tuple(float(v) for v in joint_dict["start_factors"]),
            tau_bounds_factor=tuple(float(v) for v in joint_dict["tau_bounds_factor"]),
            b_parameter_scale_nm_per_K=float(joint_dict["b_parameter_scale_nm_per_K"]),
            b_bounds_nm_per_K=tuple(float(v) for v in joint_dict["b_bounds_nm_per_K"]),
            max_nfev_varpro=int(joint_dict["max_nfev_varpro"]),
            max_nfev_joint=int(joint_dict["max_nfev_joint"]),
            ftol=float(joint_dict["ftol"]),
            xtol=float(joint_dict["xtol"]),
            gtol=float(joint_dict["gtol"]),
        )
        sequential = calibrate_jointly(
            calibration,
            cal_names,
            self.protocols,
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            method="sequential",
            config=base_cfg,
        )
        varpro = calibrate_jointly(
            calibration,
            cal_names,
            self.protocols,
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            method="varpro",
            config=base_cfg,
        )
        joint_cfg = replace(base_cfg, start_factors=(1.0,))
        joint = calibrate_jointly(
            calibration,
            cal_names,
            self.protocols,
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            method="joint",
            config=joint_cfg,
        )
        # A deliberately under-budget run demonstrates solver failure handling.
        # It is a real optimizer attempt (one function evaluation), not a
        # fabricated parameter estimate, and is exported with success=False.
        stress_cfg = replace(
            base_cfg, start_factors=(1.0,), max_nfev_varpro=1
        )
        stress_failure = calibrate_jointly(
            calibration,
            cal_names,
            self.protocols,
            self.instrument.thermal,
            self.instrument.thermo_mechanical.matrix,
            method="varpro",
            config=stress_cfg,
        )
        folder = self.results_dir / "calibration"
        for label, result in (
            ("sequential", sequential),
            ("varpro", varpro),
            ("explicit_joint", joint),
        ):
            self._write_json(f"calibration/joint_{label}.json", result.to_dict())
        self._write_json(
            "calibration/calibration_failure_demo.json",
            {
                "purpose": "deliberate numerical-budget stress test (max_nfev=1)",
                "result": stress_failure.to_dict(),
            },
        )
        # Save the P1 M3 temperature fit for the diagnostic figure.
        from .observation_model import temperature_prediction

        if "P1" in cal_names and "P1" in self.protocols:
            p1_obs = calibration[cal_names.index("P1")]
            if p1_obs.temperature is not None:
                temp_obs = p1_obs.temperature
                sim = simulate_thermal_state_space(
                    self.protocols["P1"],
                    varpro.fitted_thermal_config,
                    output_times_s=np.asarray(self.protocols["P1"].time_grid(), dtype=float),
                )
                predicted = temperature_prediction(
                    sim, temp_obs.time_s, temp_obs.sensor_indices, temp_obs.bias_C
                )
                np.savez_compressed(
                    folder / "m3_temperature_fit_P1.npz",
                    time_s=temp_obs.time_s,
                    observed_C=temp_obs.values_C,
                    predicted_C=predicted,
                    sigma_C=temp_obs.sigma_C,
                    mask=temp_obs.mask,
                    sensor_indices=np.asarray(temp_obs.sensor_indices, dtype=int),
                )
        comparison_rows = []
        for label, result in (
            ("sequential", sequential),
            ("varpro", varpro),
            ("explicit_joint", joint),
        ):
            comparison_rows.append(
                {
                    "method": label,
                    "success": result.success,
                    "runtime_s": result.runtime_s,
                    "tau_holder_1_s": float(result.tau_hat_s[0]),
                    "tau_holder_2_s": float(result.tau_hat_s[1]),
                    "tau_holder_3_s": float(result.tau_hat_s[2]),
                    "tau_holder_4_s": float(result.tau_hat_s[3]),
                    "tau_frame_s": result.tau_frame_hat_s,
                    "tau_scanner_s": result.tau_scanner_hat_s,
                    "B_rmse_nm_per_K": float(
                        np.sqrt(
                            np.mean(
                                (
                                    result.coupling_nm_per_K
                                    - self.benchmark.instruments[self.primary_id].coupling_matrix_nm_per_K
                                ) ** 2
                            )
                        )
                    ),
                    "temperature_rmse_C": result.temperature_residual_statistics.get("rms_C"),
                    "drift_rmse_x_nm": result.drift_residual_statistics.get("x", {}).get("rms_C"),
                    "drift_rmse_y_nm": result.drift_residual_statistics.get("y", {}).get("rms_C"),
                    "drift_rmse_z_nm": result.drift_residual_statistics.get("z", {}).get("rms_C"),
                    "convergence_status": result.convergence.get("status", result.convergence.get("thermal", {}).get("status", "")),
                }
            )
        pd.DataFrame(comparison_rows).to_csv(
            folder / "joint_method_comparison.csv", index=False
        )
        outcome_rows = []
        for label, result in (
            ("sequential", sequential),
            ("varpro", varpro),
            ("explicit_joint", joint),
        ):
            for record in result.per_start:
                outcome_rows.append({"method": label, **record})
        if "thermal_fit" in self.artifacts:
            for record in self.artifacts["thermal_fit"].per_start:
                outcome_rows.append({"method": "thermal_only", **record})
        for record in stress_failure.per_start:
            outcome_rows.append({"method": "stress_failure_max_nfev_1", **record})
        pd.DataFrame(outcome_rows).to_csv(
            folder / "calibration_outcomes.csv", index=False
        )
        self.artifacts["joint_sequential"] = sequential
        self.artifacts["joint_varpro"] = varpro
        self.artifacts["joint_explicit"] = joint
        self.artifacts["joint_calibration_observations"] = calibration
        self._stage_done.add("joint_calibration")
        return {
            "sequential": sequential.to_dict(),
            "varpro": varpro.to_dict(),
            "explicit_joint": joint.to_dict(),
        }

    # ------------------------------------------------------------------
    # Stage: practical identifiability and profile likelihoods
    # ------------------------------------------------------------------
    def run_practical_identifiability(self) -> dict[str, Any]:
        if "joint_varpro" not in self.artifacts:
            self.run_joint_calibration()
        varpro = self.artifacts["joint_varpro"]
        calibration, cal_names = self._calibration_datasets()
        parameterization = build_parameterization(
            varpro.fitted_thermal_config,
            varpro.coupling_nm_per_K,
            sensor_bias_C=np.zeros(4),
            active_sensor_indices=(0, 1, 2, 3),
            active_axes=("x", "y", "z"),
            include_hidden_taus=True,
            include_hidden_gains=False,
            include_coupling=True,
            include_sensor_biases=False,
        )
        result = fisher_analysis(
            calibration,
            cal_names,
            self.protocols,
            parameterization,
            config=IdentifiabilityConfig(
                rank_tolerance=float(
                    self.calibration_settings["identifiability"]["rank_tolerance"]
                ),
                weak_relative_std_threshold=float(
                    self.calibration_settings["identifiability"][
                        "weak_relative_std_threshold"
                    ]
                ),
                analysis_type="practical",
            ),
        )
        folder = self.results_dir / "identifiability"
        folder.mkdir(parents=True, exist_ok=True)
        self._write_json(
            "identifiability/practical_identifiability.json", result.to_dict()
        )
        np.savez_compressed(
            folder / "practical_sensitivity_and_covariance.npz",
            jacobian=result.jacobian,
            fisher=result.fisher,
            singular_values=result.singular_values,
            covariance_u=np.zeros((0, 0)) if result.covariance_u is None else result.covariance_u,
        )
        pd.DataFrame(
            {
                "parameter": result.parameter_names,
                "kind": parameterization.kinds,
                "physical_value": result.physical_values,
                "classification": result.classifications,
                "relative_standard_error": result.relative_standard_errors,
                "ci95_low": [
                    None if ci is None else ci[0] for ci in result.confidence_intervals
                ],
                "ci95_high": [
                    None if ci is None else ci[1] for ci in result.confidence_intervals
                ],
                "column_norm": result.column_norms,
                "null_coherence": result.null_coherence,
            }
        ).to_csv(folder / "practical_parameter_classification.csv", index=False)
        # Grouped sensitivity by output type (temperature rows vs drift axes).
        from .identifiability import build_prediction_system

        physical = parameterization.physical(parameterization.u_nominal)
        system = build_prediction_system(
            calibration,
            cal_names,
            self.protocols,
            physical[0],
            physical[1],
            physical[2],
            include_temperature=True,
            include_drift=True,
        )
        groups: dict[str, tuple[int, int]] = {
            "temperature": (0, system.n_temperature_rows),
        }
        for axis, block in system.drift_blocks.items():
            groups[f"drift_{axis}"] = (block["start"], block["stop"])
        grouped_rows = []
        for group, (start, stop) in groups.items():
            rms = np.sqrt(np.mean(result.jacobian[start:stop, :] ** 2, axis=0))
            for index, name in enumerate(result.parameter_names):
                grouped_rows.append(
                    {"output_group": group, "parameter": name, "rms_normalized_sensitivity": float(rms[index])}
                )
        pd.DataFrame(grouped_rows).to_csv(
            folder / "grouped_sensitivity_matrix.csv", index=False
        )
        self.artifacts["practical_identifiability"] = result
        self.artifacts["m3_parameterization"] = parameterization
        # Profile likelihoods for the configured selected parameters.
        profile_cfg = self.calibration_settings["profile_likelihood"]
        profiles: dict[str, Any] = {}
        n_grid = int(profile_cfg["n_grid_points"])
        profile_joint_cfg = replace(
            JointCalibrationConfig(
                lambda_d=float(self.calibration_settings["joint_calibration"]["lambda_d"]),
                lambda_r=float(self.calibration_settings["joint_calibration"]["lambda_r"]),
                regularization_scale_nm_per_K=float(
                    self.calibration_settings["joint_calibration"]["regularization_scale_nm_per_K"]
                ),
                estimate_hidden_time_constants=True,
                start_factors=tuple(
                    float(v) for v in self.calibration_settings["joint_calibration"]["start_factors"]
                ),
            ),
            max_nfev_varpro=60,
        )
        for name in profile_cfg["parameters"]:
            if name not in parameterization.names:
                continue
            index = parameterization.names.index(name)
            kind = parameterization.kinds[index]
            estimate = parameterization.parameter_physical_value(index)
            if kind == "coupling":
                std_u = (
                    float(result.standard_errors_u[index])
                    if result.standard_errors_u is not None
                    else 0.5
                )
                std_physical = std_u * parameterization.coupling_scale_nm_per_K
                grid = estimate + np.linspace(-2.5, 2.5, n_grid) * max(std_physical, 0.25)
            else:
                std_u = (
                    float(result.standard_errors_u[index])
                    if result.standard_errors_u is not None
                    else 0.1
                )
                # A holder time constant can be extraordinarily well determined.
                # Use a grid scaled by its local standard error so the profile is
                # resolved, rather than a fixed wide percentage grid.
                half_width = max(4.0 * std_u, 0.0005)
                grid = estimate * np.exp(np.linspace(-half_width, half_width, n_grid))
            profile = profile_likelihood(
                name,
                grid.tolist(),
                parameterization=parameterization,
                observations=calibration,
                protocol_names=cal_names,
                programs=self.protocols,
                b_prior=self.instrument.thermo_mechanical.matrix,
                config=profile_joint_cfg,
                max_nfev=int(profile_cfg["max_nfev"]),
            )
            for record in profile["records"]:
                record["nuisance_thermal_logs"] = list(record["nuisance_thermal_logs"])
            profiles[name] = profile
        self._write_json("identifiability/profile_likelihoods.json", profiles)
        self._stage_done.add("practical_identifiability")
        return {"fisher": result.to_dict(), "profiles": profiles}

    # ------------------------------------------------------------------
    # Stage: sensor subset practical analysis
    # ------------------------------------------------------------------
    def run_sensor_subset_analysis(self) -> dict[str, Any]:
        self._ensure_benchmark()
        if "thermal_fit" not in self.artifacts:
            self.run_thermal_identification()
        if "benchmark" not in self._stage_done:
            self.run_benchmark()
        calibration, cal_names = self._calibration_datasets()
        drift_obs = [obs.drift for obs in calibration if obs.drift is not None]
        test_name = self.test_protocol_names[0]
        test_run = self.benchmark.get(
            self.primary_id, test_name, category="matched", noise_label="nominal"
        )
        primary = self.benchmark.instruments[self.primary_id]
        observability_by_sensors = {
            tuple(result.sensor_indices): result
            for result in self.artifacts.get("observability_subsets", [])
            if result.drift_axes == ()
        }
        rows: list[dict[str, Any]] = []
        for mask in range(1, 16):
            sensor_indices = tuple(i for i in range(4) if mask & (1 << i))
            subset_temp_obs = []
            for obs in calibration:
                temp = obs.temperature
                if temp is None:
                    continue
                local = [temp.sensor_indices.index(i) for i in sensor_indices]
                subset_temp_obs.append(
                    TemperatureObservation(
                        time_s=temp.time_s.copy(),
                        sensor_indices=sensor_indices,
                        values_C=temp.values_C[:, local].copy(),
                        sigma_C=temp.sigma_C[:, local].copy(),
                        mask=temp.mask[:, local].copy(),
                        bias_C=temp.bias_C[local].copy(),
                    )
                )
            subset_names = [name for name, obs in zip(cal_names, calibration) if obs.temperature is not None]
            subset_fit = identify_holder_time_constants(
                subset_temp_obs,
                subset_names,
                self.protocols,
                self.instrument.thermal,
                config=ThermalIdentificationConfig(
                    start_factors=(1.0,),
                    max_nfev=int(self.calibration_settings["sensor_subset_analysis"]["max_nfev"]),
                ),
            )
            thermal_subset = replace(
                self.instrument.thermal, tau_holder_s=tuple(float(v) for v in subset_fit.tau_hat_s)
            )
            features = self._features_for_protocols(thermal_subset, cal_names)
            coupling = estimate_coupling(
                drift_obs,
                cal_names,
                features,
                config=CouplingIdentificationConfig(method="wls"),
            )
            # Held-out drift prediction at the calibration-set thermal estimate.
            test_thermal = simulate_thermal_state_space(
                self.protocols[test_name],
                thermal_subset,
                output_times_s=np.asarray(self.protocols[test_name].time_grid(), dtype=float),
            )
            test_drift = compute_drift(
                test_thermal,
                DriftModelConfig(
                    tuple(tuple(float(v) for v in row) for row in coupling.coupling_nm_per_K)
                ),
            )
            error = test_drift.displacement_nm - test_run.truth.drift_nm
            observed_errors = [
                abs(subset_fit.tau_hat_s[i] - primary.thermal.tau_holder_s[i])
                for i in sensor_indices
            ]
            unobserved = [i for i in range(4) if i not in sensor_indices]
            obs_result = observability_by_sensors.get(sensor_indices)
            rows.append(
                {
                    "sensor_indices": list(sensor_indices),
                    "n_sensors": len(sensor_indices),
                    "unobserved_sensor_indices": unobserved,
                    "observable_dimension_temperature_only": None if obs_result is None else obs_result.rank,
                    "thermal_fit_success": bool(subset_fit.success),
                    "observed_tau_rmse_s": float(np.sqrt(np.mean(np.square(observed_errors)))) if observed_errors else None,
                    "unobserved_tau_deviation_from_nominal_rmse_s": float(
                        np.sqrt(
                            np.mean(
                                [
                                    (subset_fit.tau_hat_s[i] - primary.thermal.tau_holder_s[i]) ** 2
                                    for i in unobserved
                                ]
                            )
                        )
                    )
                    if unobserved
                    else 0.0,
                    "heldout_drift_rmse_x_nm": float(np.sqrt(np.mean(error[:, 0] ** 2))),
                    "heldout_drift_rmse_y_nm": float(np.sqrt(np.mean(error[:, 1] ** 2))),
                    "heldout_drift_rmse_z_nm": float(np.sqrt(np.mean(error[:, 2] ** 2))),
                    "heldout_lateral_rmse_nm": float(
                        np.sqrt(np.mean(np.hypot(error[:, 0], error[:, 1]) ** 2))
                    ),
                }
            )
        folder = self.results_dir / "observability"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(folder / "sensor_subset_practical_analysis.csv", index=False)
        self._write_json("observability/sensor_subset_practical_analysis.json", {"rows": rows})
        self.artifacts["sensor_subset_analysis"] = rows
        self._stage_done.add("sensor_subset_analysis")
        return {"rows": rows}

    # ------------------------------------------------------------------
    # Stage: validation models M0--M4
    # ------------------------------------------------------------------
    def run_model_validation(self) -> dict[str, Any]:
        if "joint_varpro" not in self.artifacts:
            self.run_joint_calibration()
        if "thermal_fit" not in self.artifacts:
            self.run_thermal_identification()
        if "coupling_estimate" not in self.artifacts:
            self.run_coupling_identification()
        nominal_thermal = self.instrument.thermal
        nominal_b = self.instrument.thermo_mechanical.matrix
        thermal_fit = self.artifacts["thermal_fit"]
        thermal_m1 = replace(
            nominal_thermal, tau_holder_s=tuple(float(v) for v in thermal_fit.tau_hat_s)
        )
        sequential = self.artifacts["joint_sequential"]
        varpro = self.artifacts["joint_varpro"]
        # Alternative reciprocal network with nominal conductances and a
        # conditionally calibrated B.
        network = build_bidirectional_network(
            nominal_thermal,
            holder_neighbour_coupling_fraction=float(
                self.calibration_settings["observability"][
                    "holder_neighbour_coupling_fraction"
                ]
            ),
        )
        calibration, cal_names = self._calibration_datasets()
        network_features = {}
        for name in cal_names:
            net_result = simulate_network(
                self.protocols[name], network,
                output_times_s=np.asarray(self.protocols[name].time_grid(), dtype=float),
            )
            network_features[name] = feature_trajectory_from_thermal(net_result)
        network_coupling = estimate_coupling(
            [obs.drift for obs in calibration if obs.drift is not None],
            cal_names,
            network_features,
            config=CouplingIdentificationConfig(method="wls"),
        )
        model_defs = [
            ("M0_uncalibrated", nominal_thermal, nominal_b, "phase1_six_state", {}),
            (
                "M1_holder_thermal",
                thermal_m1,
                nominal_b,
                "phase1_six_state",
                {"holder_taus_estimated": True, "hidden_taus_fixed": True},
            ),
            (
                "M2_calibrated_coupling",
                thermal_m1,
                self.artifacts["coupling_estimate"].coupling_nm_per_K,
                "phase1_six_state",
                {"holder_taus_estimated": True, "coupling_estimated": True},
            ),
            (
                "M3_joint_identifiable",
                varpro.fitted_thermal_config,
                varpro.coupling_nm_per_K,
                "phase1_six_state",
                {"hidden_taus_estimated": True, "gains_fixed": True},
            ),
        ]
        protocol_names = list(self.validation_protocol_names) + list(self.test_protocol_names)
        folder = self.results_dir / "validation"
        folder.mkdir(parents=True, exist_ok=True)
        comparisons: dict[str, Any] = {}
        prediction_arrays: dict[str, Any] = {}
        image_arrays: dict[str, Any] = {}
        model_objects: dict[str, dict[str, Any]] = {}
        for protocol_name in protocol_names:
            truth_run = self.benchmark.get(
                self.primary_id, protocol_name, category="matched", noise_label="nominal"
            )
            truth_scan = simulate_raster_scan(
                truth_run.truth.drift_trajectory(),
                self.surface,
                self.scan,
                self.protocols[protocol_name],
            )
            protocol_results: dict[str, Any] = {}
            protocol_models: dict[str, Any] = {}
            for model_name, thermal_cfg, coupling, kind, params in model_defs:
                model = simulate_phase1_model(
                    self.protocols[protocol_name],
                    thermal_cfg,
                    coupling,
                    self.scan,
                    self.surface,
                    model_name=model_name,
                    model_kind=kind,
                    parameter_summary=params,
                )
                protocol_models[model_name] = model
                comparison = compare_model_to_truth(
                    model,
                    truth_run.truth,
                    truth_scan,
                    self.protocols[protocol_name],
                    self.surface,
                    scan_start_time_s=truth_scan.scan_start_time_s,
                    scan_end_time_s=truth_scan.scan_end_time_s,
                )
                protocol_results[model_name] = comparison
                prediction_arrays[f"{protocol_name}_{model_name}_drift_nm"] = (
                    model.drift.displacement_nm
                )
                prediction_arrays[f"{protocol_name}_{model_name}_time_s"] = model.drift.time_s
                image_arrays[f"{protocol_name}_{model_name}_image_nm"] = model.scan.image_xyz_nm
            # Alternative reciprocal network model.
            model_m4 = simulate_network_model(
                self.protocols[protocol_name],
                network,
                network_coupling.coupling_nm_per_K,
                self.scan,
                self.surface,
                model_name="M4_bidirectional_network",
                parameter_summary={"coupling_refit": True, "nominal_topology": True},
            )
            protocol_models["M4_bidirectional_network"] = model_m4
            comparison = compare_model_to_truth(
                model_m4,
                truth_run.truth,
                truth_scan,
                self.protocols[protocol_name],
                self.surface,
                scan_start_time_s=truth_scan.scan_start_time_s,
                scan_end_time_s=truth_scan.scan_end_time_s,
            )
            protocol_results["M4_bidirectional_network"] = comparison
            prediction_arrays[f"{protocol_name}_M4_bidirectional_network_drift_nm"] = (
                model_m4.drift.displacement_nm
            )
            prediction_arrays[f"{protocol_name}_M4_bidirectional_network_time_s"] = (
                model_m4.drift.time_s
            )
            image_arrays[f"{protocol_name}_M4_bidirectional_network_image_nm"] = model_m4.scan.image_xyz_nm
            image_arrays[f"{protocol_name}_ground_truth_image_nm"] = truth_scan.image_xyz_nm
            image_arrays[f"{protocol_name}_reference_image_nm"] = truth_scan.reference_height_nm
            comparisons[protocol_name] = protocol_results
            model_objects[protocol_name] = protocol_models
            # Save noisy observations for diagnostic and validation figures.
            observed_run = self.benchmark.get(
                self.primary_id, protocol_name, category="matched", noise_label="nominal"
            ).observation
            obs_arrays: dict[str, Any] = {}
            if observed_run.temperature is not None:
                temp = observed_run.temperature
                obs_arrays.update(
                    {
                        "temperature_time_s": temp.time_s,
                        "temperature_observed_C": temp.values_C,
                        "temperature_sigma_C": temp.sigma_C,
                        "temperature_mask": temp.mask,
                        "temperature_sensor_indices": np.asarray(temp.sensor_indices, dtype=int),
                    }
                )
            if observed_run.drift is not None:
                drift_obs = observed_run.drift
                obs_arrays.update(
                    {
                        "drift_time_s": drift_obs.time_s,
                        "drift_observed_nm": drift_obs.values_nm,
                        "drift_sigma_nm": drift_obs.sigma_nm,
                        "drift_mask": drift_obs.mask,
                        "drift_axes": np.asarray(drift_obs.axes, dtype=str),
                    }
                )
            if obs_arrays:
                np.savez_compressed(
                    folder / f"observed_{protocol_name}.npz", **obs_arrays
                )
        self._write_json("validation/model_comparison.json", comparisons)
        rows = []
        for protocol_name, models in comparisons.items():
            for model_name, result in models.items():
                rows.append(
                    {
                        "protocol": protocol_name,
                        "model": model_name,
                        "thermal_rmse_C": result["thermal_metrics"]["rmse_C"],
                        "thermal_mae_C": result["thermal_metrics"]["mae_C"],
                        "thermal_lag_63_s": result["thermal_metrics"]["thermal_lag_error_63pct_s"],
                        "peak_temperature_error_C": result["thermal_metrics"]["peak_holder_mean_error_C"],
                        "holding_relaxation_error_C": result["thermal_metrics"]["holding_period_relaxation_error_C"],
                        "drift_rmse_x_nm": result["drift_metrics"]["rmse_x_nm"],
                        "drift_rmse_y_nm": result["drift_metrics"]["rmse_y_nm"],
                        "drift_rmse_z_nm": result["drift_metrics"]["rmse_z_nm"],
                        "lateral_vector_error_rmse_nm": result["drift_metrics"]["lateral_vector_error_rmse_nm"],
                        "speed_rmse_nm_s": result["drift_metrics"]["speed_rmse_nm_s"],
                        "peak_lateral_error_nm": result["drift_metrics"]["peak_lateral_error_nm"],
                        "intra_scan_max_lateral_error_nm": result["drift_metrics"]["intra_scan_max_lateral_displacement_error_nm"],
                        "direction_error_mean_deg": result["drift_metrics"]["direction_error_mean_deg"],
                        "image_rmse_vs_ground_truth_nm": result["image_metrics"]["predicted_vs_ground_truth_distorted"]["rmse_nm"],
                        "image_mae_vs_ground_truth_nm": result["image_metrics"]["predicted_vs_ground_truth_distorted"]["mae_nm"],
                        "image_ssim_vs_ground_truth": result["image_metrics"]["predicted_vs_ground_truth_distorted"]["ssim"],
                        "image_rmse_vs_reference_nm": result["image_metrics"]["predicted_vs_reference_surface"]["rmse_nm"],
                        "feature_localization_mean_error_nm": result["image_metrics"]["predicted_feature_localization"]["mean_error_nm"],
                        "geometric_distortion_error_nm": result["image_metrics"]["geometric_distortion_error_nm"],
                    }
                )
        pd.DataFrame(rows).to_csv(folder / "model_comparison.csv", index=False)
        self._save_npz(
            "validation/model_predictions.npz",
            **{key: value for key, value in prediction_arrays.items() if isinstance(value, np.ndarray)},
        )
        self._save_npz(
            "validation/images.npz", **image_arrays
        )
        self.artifacts["validation"] = comparisons
        self.artifacts["validation_model_objects"] = model_objects
        self.artifacts["network"] = network
        self.artifacts["network_coupling"] = network_coupling
        self._stage_done.add("model_validation")
        return {
            "protocols": protocol_names,
            "models": list(model_defs and [d[0] for d in model_defs] + ["M4_bidirectional_network"]),
            "behavior": "M0-M4 evaluated on held-out protocols",
        }

    # ------------------------------------------------------------------
    # Stage: model-mismatch robustness
    # ------------------------------------------------------------------
    def run_model_mismatch(self) -> dict[str, Any]:
        self._ensure_benchmark()
        if "joint_varpro" not in self.artifacts:
            self.run_joint_calibration()
        if "validation" not in self.artifacts:
            self.run_model_validation()
        base_joint_cfg = JointCalibrationConfig(
            lambda_d=float(self.calibration_settings["joint_calibration"]["lambda_d"]),
            lambda_r=float(self.calibration_settings["joint_calibration"]["lambda_r"]),
            regularization_scale_nm_per_K=float(
                self.calibration_settings["joint_calibration"]["regularization_scale_nm_per_K"]
            ),
            estimate_hidden_time_constants=True,
            start_factors=(1.0,),
            max_nfev_varpro=int(self.calibration_settings["joint_calibration"]["max_nfev_varpro"]),
        )
        test_name = self.test_protocol_names[0]
        primary = self.benchmark.instruments[self.primary_id]
        rows: list[dict[str, Any]] = []
        mismatch_models: dict[str, Any] = {}
        categories = ["matched"] + [f"mismatch_{name}" for name in self.benchmark.config.mismatch_mechanisms]
        for category in categories:
            calibration, cal_names = self._calibration_datasets(category=category)
            fit = calibrate_jointly(
                calibration,
                cal_names,
                self.protocols,
                self.instrument.thermal,
                self.instrument.thermo_mechanical.matrix,
                method="varpro",
                config=base_joint_cfg,
            )
            truth_run = self.benchmark.get(
                self.primary_id, test_name, category=category, noise_label="nominal"
            )
            truth_scan = simulate_raster_scan(
                truth_run.truth.drift_trajectory(),
                self.surface,
                self.scan,
                self.protocols[test_name],
            )
            model = simulate_phase1_model(
                self.protocols[test_name],
                fit.fitted_thermal_config,
                fit.coupling_nm_per_K,
                self.scan,
                self.surface,
                model_name=f"M3_{category}",
                parameter_summary={"category": category},
            )
            comparison = compare_model_to_truth(
                model,
                truth_run.truth,
                truth_scan,
                self.protocols[test_name],
                self.surface,
                scan_start_time_s=truth_scan.scan_start_time_s,
                scan_end_time_s=truth_scan.scan_end_time_s,
            )
            mismatch_models[category] = (fit, model, comparison)
            rows.append(
                {
                    "category": category,
                    "fit_success": fit.success,
                    "runtime_s": fit.runtime_s,
                    "tau_holder_rmse_vs_primary_s": float(
                        np.sqrt(
                            np.mean(
                                (fit.tau_hat_s - primary.thermal.tau_holder_s) ** 2
                            )
                        )
                    ),
                    "B_rmse_vs_primary_nm_per_K": float(
                        np.sqrt(
                            np.mean(
                                (
                                    fit.coupling_nm_per_K
                                    - primary.coupling_matrix_nm_per_K
                                )
                                ** 2
                            )
                        )
                    ),
                    "test_drift_rmse_x_nm": comparison["drift_metrics"]["rmse_x_nm"],
                    "test_drift_rmse_y_nm": comparison["drift_metrics"]["rmse_y_nm"],
                    "test_drift_rmse_z_nm": comparison["drift_metrics"]["rmse_z_nm"],
                    "test_image_rmse_vs_ground_truth_nm": comparison["image_metrics"][
                        "predicted_vs_ground_truth_distorted"
                    ]["rmse_nm"],
                    "test_image_ssim_vs_ground_truth": comparison["image_metrics"][
                        "predicted_vs_ground_truth_distorted"
                    ]["ssim"],
                }
            )
        folder = self.results_dir / "validation"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(folder / "model_mismatch_robustness.csv", index=False)
        self._write_json(
            "validation/model_mismatch_robustness.json",
            {"rows": rows, "mechanisms": list(self.benchmark.config.mismatch_mechanisms)},
        )
        self.artifacts["mismatch_models"] = mismatch_models
        self._stage_done.add("model_mismatch")
        return {"rows": rows}

    # ------------------------------------------------------------------
    # Stage: experimental design
    # ------------------------------------------------------------------
    def run_experimental_design(self) -> dict[str, Any]:
        if "joint_varpro" not in self.artifacts:
            self.run_joint_calibration()
        calibration_parameterization = self.artifacts.get("m3_parameterization")
        if calibration_parameterization is None:
            self.run_practical_identifiability()
            calibration_parameterization = self.artifacts["m3_parameterization"]
        varpro = self.artifacts["joint_varpro"]
        design_config = DesignAnalysisConfig(
            sampling_interval_s=float(self.observation_settings.get("sampling_interval_s", 1.0)),
            temperature_noise_std_C=float(self.observation_settings["sensors"]["noise_std_C"]),
            drift_noise_std_nm=tuple(
                float(v) for v in self.observation_settings["drift"]["noise_std_nm"]
            ),
            reference_protocol_name=self.calibration_protocol_names[0],
        )
        design = analyze_protocol_candidates(
            self.protocols,
            self.protocols,
            varpro.fitted_thermal_config,
            varpro.coupling_nm_per_K,
            parameterization=calibration_parameterization,
            config=design_config,
        )
        folder = self.results_dir / "experimental_design"
        folder.mkdir(parents=True, exist_ok=True)
        self._write_json("experimental_design/design_protocol_analysis.json", design)
        rows = []
        for score in design["scores"]:
            rows.append(
                {
                    "protocol": score["protocol_name"],
                    "duration_s": score["duration_s"],
                    "peak_temperature_C": score["peak_temperature_C"],
                    "identifiable_rank": score["identifiable_rank"],
                    "n_parameters": score["n_parameters"],
                    "min_informative_singular_value": score["min_informative_singular_value"],
                    "log_determinant_information": score["log_determinant_information"],
                    "a_optimality_trace_inverse": score["a_optimality_trace_inverse"],
                    "expected_drift_prediction_rms_std_nm": score["expected_drift_prediction_rms_std_nm"],
                    "within_duration_constraint": score["within_duration_constraint"],
                    "within_temperature_constraint": score["within_temperature_constraint"],
                }
            )
        pd.DataFrame(rows).to_csv(folder / "design_protocol_scores.csv", index=False)
        best_name = design["ranking_lowest_expected_drift_uncertainty"][0]
        best_protocol = self.protocols[best_name]
        rate_rows = sampling_rate_sweep(
            best_name if False else best_protocol,
            varpro.fitted_thermal_config,
            varpro.coupling_nm_per_K,
            parameterization=calibration_parameterization,
            config=design_config,
        )
        pd.DataFrame(rate_rows).to_csv(folder / "sampling_rate_sweep.csv", index=False)
        noise_rows = noise_level_sweep(
            best_protocol,
            varpro.fitted_thermal_config,
            varpro.coupling_nm_per_K,
            parameterization=calibration_parameterization,
            config=design_config,
        )
        pd.DataFrame(noise_rows).to_csv(folder / "noise_level_sweep.csv", index=False)
        axis_rows = axis_availability_sweep(
            best_protocol,
            varpro.fitted_thermal_config,
            varpro.coupling_nm_per_K,
            config=design_config,
        )
        pd.DataFrame(axis_rows).to_csv(folder / "axis_availability_sweep.csv", index=False)
        # Cooling-duration sweep on a P4-like excitation, with a calibration
        # protocol held as the fixed reference schedule for the propagated drift
        # metric.  The held-out test protocol is never used as the reference.
        cooling_base = self.protocols["P4"]
        cooling_variants = {
            f"P4_cooling_{duration}s": replace(
                cooling_base, name=f"P4_cooling_{duration}s", cooling_duration_s=float(duration)
            )
            for duration in (150.0, 300.0, 600.0, 900.0)
        }
        reference_name = self.calibration_protocol_names[0]
        cooling_map = {f"{reference_name}_reference": self.protocols[reference_name], **cooling_variants}
        cooling_design = analyze_protocol_candidates(
            cooling_map,
            cooling_map,
            varpro.fitted_thermal_config,
            varpro.coupling_nm_per_K,
            parameterization=calibration_parameterization,
            config=replace(design_config, reference_protocol_name=f"{reference_name}_reference"),
            reference_protocol_name=f"{reference_name}_reference",
        )
        cooling_rows = [
            {
                "protocol": score["protocol_name"],
                "duration_s": score["duration_s"],
                "peak_temperature_C": score["peak_temperature_C"],
                "identifiable_rank": score["identifiable_rank"],
                "min_informative_singular_value": score["min_informative_singular_value"],
                "log_determinant_information": score["log_determinant_information"],
                "expected_drift_prediction_rms_std_nm": score[
                    "expected_drift_prediction_rms_std_nm"
                ],
            }
            for score in cooling_design["scores"]
            if score["protocol_name"].startswith("P4_cooling_")
        ]
        pd.DataFrame(cooling_rows).to_csv(
            folder / "cooling_duration_sweep.csv", index=False
        )
        self._write_json(
            "experimental_design/cooling_duration_analysis.json", cooling_design
        )
        recommendations = {
            "protocol_ranking_lowest_expected_drift_uncertainty": design[
                "ranking_lowest_expected_drift_uncertainty"
            ],
            "best_candidate_protocol": best_name,
            "best_candidate_summary": next(
                score for score in design["scores"] if score["protocol_name"] == best_name
            ),
            "recommended_protocols": [
                design["ranking_lowest_expected_drift_uncertainty"][i]
                for i in range(min(3, len(design["ranking_lowest_expected_drift_uncertainty"])))
            ],
            "sampling_rate_recommendation": {
                "best_interval_s": min(
                    rate_rows,
                    key=lambda row: row["min_informative_singular_value"] or -np.inf,
                )["sampling_interval_s"],
                "note": "The information decreases as the sampling interval grows; 1 s or faster is preferred for the tested thermal time constants.",
            },
            "cooling_duration_note": (
                "A cooling-duration sweep on a P4-like excitation is saved in "
                "cooling_duration_sweep.csv; within the tested 150-900 s range, "
                "the shortest cooling gave the lowest expected drift uncertainty, "
                "but this is schedule-specific and not a general recommendation."
            ),
            "cooling_duration_ranking": [
                row["protocol"]
                for row in sorted(
                    cooling_rows,
                    key=lambda row: row["expected_drift_prediction_rms_std_nm"],
                )
            ],
            "measurement_axes_recommendation": {
                "preferred": ["x", "y", "z"],
                "xy_only": "Supported, but Z coupling coefficients are then unidentifiable and left NaN.",
            },
            "sensor_recommendation": {
                "preferred": "all four holder sensors",
                "note": "Any holder-only subset leaves the hidden frame/scanner states unobservable; fewer sensors also reduce identified thermal parameters.",
            },
            "independent_hidden_temperature_measurement": {
                "recommended": True,
                "reason": (
                    "Independent frame and scanner temperature measurements would break the "
                    "gain-coupling scaling degeneracy and anchor hidden-mode labels. They are "
                    "not available in the present synthetic benchmark."
                ),
            },
            "metadata_required_for_real_experiments": [
                "experiment_id and protocol_name",
                "time_s with monotonic timestamps and time unit",
                "stage_temperature_C and all holder sensor channels with units",
                "XYZ drift with explicit sign convention and reference time",
                "ambient temperature and sensor biases if independently calibrated",
                "frame timing, frame rate, pixel size, and scan direction",
                "per-channel uncertainty estimates",
                "sample, probe, stage, and instrument compatibility notes",
            ],
            "safety_note": (
                "All temperature limits and durations are illustrative simulation settings. "
                "Do not apply a simulated thermal protocol to a real AFM without checking "
                "instrument, stage, probe, and sample compatibility."
            ),
            "test_protocol_leakage": (
                "The calibration/test split is by complete runs, and the test protocol P5 "
                "was not used in fitting or regularization selection."
            ),
        }
        self._write_json("experimental_design/recommendations.json", recommendations)
        self.artifacts["experimental_design"] = design
        self.artifacts["design_best_protocol"] = best_name
        self.artifacts["design_sampling_rate"] = rate_rows
        self.artifacts["design_noise_sweep"] = noise_rows
        self.artifacts["design_axis_sweep"] = axis_rows
        self.artifacts["design_cooling_sweep"] = cooling_rows
        self._stage_done.add("experimental_design")
        return {"design": design, "recommendations": recommendations}

    # ------------------------------------------------------------------
    # Stage: uncertainty
    # ------------------------------------------------------------------
    def run_uncertainty(self) -> dict[str, Any]:
        if "practical_identifiability" not in self.artifacts:
            self.run_practical_identifiability()
        if "validation" not in self.artifacts:
            self.run_model_validation()
        parameterization = self.artifacts["m3_parameterization"]
        practical = self.artifacts["practical_identifiability"]
        if practical.covariance_u is None:
            raise RuntimeError(
                "The joint FIM is rank deficient; refusing to sample an inverted singular FIM."
            )
        calibration, cal_names = self._calibration_datasets()
        varpro = self.artifacts["joint_varpro"]
        test_name = self.test_protocol_names[0]
        truth_run = self.benchmark.get(
            self.primary_id, test_name, category="matched", noise_label="nominal"
        )
        truth_scan = simulate_raster_scan(
            truth_run.truth.drift_trajectory(),
            self.surface,
            self.scan,
            self.protocols[test_name],
        )
        ucfg_dict = self.uncertainty_settings
        ucfg = UncertaintyConfig(
            n_parameter_realizations=int(ucfg_dict["n_parameter_realizations"]),
            n_initial_state_realizations=int(ucfg_dict["n_initial_state_realizations"]),
            n_bootstrap=int(ucfg_dict["n_bootstrap"]),
            n_coverage_replicates=int(ucfg_dict["n_coverage_replicates"]),
            confidence_level=float(ucfg_dict["confidence_level"]),
            block_length_samples=int(ucfg_dict["block_length_samples"]),
            random_seed=int(ucfg_dict["random_seed"]),
            initial_state_std_C=tuple(
                float(v) for v in ucfg_dict["initial_state_std_C"]
            ),
            image_metrics_for_initial_state=bool(
                ucfg_dict.get("image_metrics_for_initial_state", True)
            ),
        )
        model_form = {}
        if "validation_model_objects" in self.artifacts:
            for model_name, model in self.artifacts["validation_model_objects"][test_name].items():
                model_form[model_name] = (model.drift.time_s.copy(), model.drift.displacement_nm.copy())
        result = run_uncertainty_analysis(
            parameterization=parameterization,
            covariance_u=practical.covariance_u,
            fitted_thermal_config=varpro.fitted_thermal_config,
            fitted_coupling_nm_per_K=varpro.coupling_nm_per_K,
            calibration_observations=calibration,
            calibration_protocols=cal_names,
            programs=self.protocols,
            forecast_protocol_name=test_name,
            surface=self.surface,
            scan_config=self.scan,
            truth_run=truth_run.truth,
            ground_truth_image_nm=truth_scan.image_xyz_nm,
            measurement_sigma_C=float(self.observation_settings["sensors"]["noise_std_C"]),
            measurement_sigma_nm=tuple(
                float(v) for v in self.observation_settings["drift"]["noise_std_nm"]
            ),
            model_form_predictions=model_form or None,
            config=ucfg,
        )
        folder = self.results_dir / "uncertainty"
        folder.mkdir(parents=True, exist_ok=True)
        self._write_json(
            "uncertainty/uncertainty_report.json",
            result.to_dict(include_samples=False),
        )
        arrays = {
            "time_s": result.time_s,
            "temperature_parameter_median_C": result.temperature_parameter_median_C,
            "temperature_parameter_lower_C": result.temperature_parameter_lower_C,
            "temperature_parameter_upper_C": result.temperature_parameter_upper_C,
            "temperature_prediction_lower_C": result.temperature_prediction_lower_C,
            "temperature_prediction_upper_C": result.temperature_prediction_upper_C,
            "drift_parameter_median_nm": result.drift_parameter_median_nm,
            "drift_parameter_lower_nm": result.drift_parameter_lower_nm,
            "drift_parameter_upper_nm": result.drift_parameter_upper_nm,
            "drift_prediction_lower_nm": result.drift_prediction_lower_nm,
            "drift_prediction_upper_nm": result.drift_prediction_upper_nm,
            "drift_samples_nm": result.drift_samples_nm,
            "temperature_samples_C": result.temperature_samples_C,
            "peak_lateral_nm": result.peak_lateral_nm,
            "intra_scan_lateral_nm": result.intra_scan_lateral_nm,
            "image_rmse_vs_reference_nm": result.image_rmse_vs_reference_nm,
            "image_rmse_vs_ground_truth_nm": result.image_rmse_vs_ground_truth_nm,
            "feature_localization_mean_error_nm": result.feature_localization_mean_error_nm,
            "parameter_u_samples": result.parameter_samples["u"],
            "parameter_tau_holder_samples_s": result.parameter_samples["tau_holder_s"],
            "parameter_tau_frame_samples_s": result.parameter_samples["tau_frame_s"],
            "parameter_tau_scanner_samples_s": result.parameter_samples["tau_scanner_s"],
            "parameter_coupling_samples_nm_per_K": result.parameter_samples["coupling_nm_per_K"],
        }
        if result.image_median_combined_nm is not None:
            arrays.update(
                {
                    "image_median_combined_nm": result.image_median_combined_nm,
                    "image_std_combined_nm": result.image_std_combined_nm,
                    "image_lower_combined_nm": result.image_lower_combined_nm,
                    "image_upper_combined_nm": result.image_upper_combined_nm,
                }
            )
        np.savez_compressed(folder / "uncertainty_arrays.npz", **arrays)
        self.artifacts["uncertainty"] = result
        self._stage_done.add("uncertainty")
        return result.to_dict(include_samples=False)

    # ------------------------------------------------------------------
    # Figures and package manifest
    # ------------------------------------------------------------------
    def run_figures(self, *, svg: bool = False) -> dict[str, str]:
        from .phase2_visualization import plot_all_phase2_figures

        paths = plot_all_phase2_figures(
            project_root=self.project_root,
            results_dir=self.results_dir,
            save_svg=svg,
        )
        self.artifacts["figures"] = paths
        self._stage_done.add("figures")
        return paths

    def write_manifest(self) -> dict[str, Any]:
        import importlib.metadata as md
        from datetime import datetime, timezone

        versions = {}
        for package in ("numpy", "scipy", "matplotlib", "pandas", "PyYAML", "pytest"):
            try:
                versions[package] = md.version(package)
            except md.PackageNotFoundError:
                versions[package] = None
        manifest = {
            "phase": 2,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "package_versions": versions,
            "random_seeds": {
                "benchmark": self.calibration_settings["benchmark"]["random_seed"],
                "sensor_measurements": self.instrument.sensors.random_seed,
                "uncertainty": self.uncertainty_settings["random_seed"],
            },
            "protocol_splits": {
                key: list(value) for key, value in self.protocol_splits.items()
            },
            "solver": "exact piecewise-linear state-space propagation for inverse modelling; Phase 1 solve_ivp baseline preserved",
            "iterations": {
                "thermal_identification": int(self.calibration_settings["thermal_identification"]["max_nfev"]),
                "varpro": int(self.calibration_settings["joint_calibration"]["max_nfev_varpro"]),
                "explicit_joint": int(self.calibration_settings["joint_calibration"]["max_nfev_joint"]),
            },
            "stage_completed": sorted(self._stage_done),
            "software_project_root": str(self.project_root),
            "results_directory": str(self.results_dir),
        }
        write_json(manifest, self.results_dir / "phase2_run_manifest.json")
        return manifest

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------
    def run_all(self, *, svg: bool = False, run_sensor_subsets: bool = True,
                run_profiles_in_identifiability: bool = True) -> dict[str, Any]:
        self.run_audit()
        self.run_state_space()
        self.run_benchmark()
        self.run_identifiability()
        self.run_thermal_identification()
        self.run_coupling_identification()
        self.run_joint_calibration()
        self.run_practical_identifiability()
        if run_sensor_subsets:
            self.run_sensor_subset_analysis()
        self.run_model_validation()
        self.run_model_mismatch()
        self.run_experimental_design()
        self.run_uncertainty()
        self.run_figures(svg=svg)
        return self.write_manifest()


__all__ = ["Phase2Runner"]
