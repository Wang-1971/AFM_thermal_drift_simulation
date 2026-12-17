"""Application-derived metrics and image-level checks for Phase 3A.2."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .phase3_forecast import interpolate_theta, physical_increment
from .phase3_simulation import (
    sparse_frame_xy_history,
    temperature_history,
)
from .phase3a1_estimation import load_a1_decompositions
from .phase3a2_config import MeasurementConfig, Phase3A2Config, load_phase3a2_config
from .phase3a2_estimation import (
    apply_adaptation_rule,
    build_scalar_system,
    fit_scalar_base,
    forecast_strategy,
    load_adaptation_rules,
)
from .phase3a2_pipeline import Phase3A2Runner
from .phase3a2_simulation import (
    Phase3A2PriorSpec,
    Phase3A2RunSpec,
    build_phase3a2_instruments,
    make_phase3a2_truth,
    phase3a2_group_assignments,
)
from .raster_scan import simulate_raster_scan
from .reference_surface import (
    ReferenceSurfaceConfig,
    build_synthetic_reference_surface,
)
from .synthetic_benchmark import GeneralDriftTrajectory


def _application_surface(fov_nm: float, variant: str) -> Any:
    default = ReferenceSurfaceConfig()
    scale = float(fov_nm) / float(default.fov_width_nm)
    variant_scale = {"nominal": 1.0, "small": 0.5, "large": 1.5}.get(variant)
    if variant_scale is None:
        raise ValueError(f"Unknown feature variant {variant!r}")
    particles = tuple(
        replace(
            particle,
            x_nm=float(particle.x_nm) * scale,
            y_nm=float(particle.y_nm) * scale,
            sigma_nm=float(particle.sigma_nm) * scale * variant_scale,
        )
        for particle in default.isolated_particles
    )
    array = default.particle_array
    if array is not None:
        array = replace(
            array,
            x_start_nm=float(array.x_start_nm) * scale,
            y_start_nm=float(array.y_start_nm) * scale,
            spacing_x_nm=float(array.spacing_x_nm) * scale,
            spacing_y_nm=float(array.spacing_y_nm) * scale,
            sigma_nm=float(array.sigma_nm) * scale * variant_scale,
        )
    line = default.calibration_line
    if line is not None:
        line = replace(
            line,
            x_start_nm=float(line.x_start_nm) * scale,
            y_start_nm=float(line.y_start_nm) * scale,
            x_end_nm=float(line.x_end_nm) * scale,
            y_end_nm=float(line.y_end_nm) * scale,
            width_sigma_nm=float(line.width_sigma_nm) * scale * variant_scale,
        )
    texture = default.texture
    if texture is not None:
        texture = replace(
            texture,
            wavelength_x_nm=float(texture.wavelength_x_nm) * scale,
            wavelength_y_nm=float(texture.wavelength_y_nm) * scale,
        )
    config = replace(
        default,
        name=f"phase3a2_surface_fov{int(fov_nm)}_{variant}",
        fov_width_nm=float(fov_nm),
        fov_height_nm=float(fov_nm),
        margin_x_nm=1.00 * float(fov_nm),
        margin_y_nm=1.00 * float(fov_nm),
        isolated_particles=particles,
        particle_array=array,
        calibration_line=line,
        texture=texture,
    )
    return build_synthetic_reference_surface(config)


def _surface_gradient(surface: Any) -> float:
    height = np.asarray(surface.height_nm, dtype=float)
    x = np.asarray(surface.x_nm, dtype=float)
    y = np.asarray(surface.y_nm, dtype=float)
    dy, dx = np.gradient(height, y, x)
    return float(np.mean(np.hypot(dx, dy)))


def _predict_trajectory(
    times_s: np.ndarray,
    xy_nm: np.ndarray,
    z_nm: np.ndarray,
) -> GeneralDriftTrajectory:
    times = np.asarray(times_s, dtype=float)
    displacement = np.column_stack(
        [
            np.asarray(xy_nm, dtype=float)[:, 0],
            np.asarray(xy_nm, dtype=float)[:, 1],
            np.asarray(z_nm, dtype=float),
        ]
    )
    return GeneralDriftTrajectory(
        time_s=times,
        displacement_nm=displacement,
        velocity_nm_s=np.zeros_like(displacement),
        theta=np.zeros((times.size, 5), dtype=float),
        mode_contributions_nm=np.zeros((times.size, 3, 5), dtype=float),
        feature_names=(
            "holder_mean",
            "east_west_difference",
            "north_south_difference",
            "frame",
            "scanner",
        ),
        coupling_matrix=np.zeros((3, 5), dtype=float),
        config=None,
    )


def _feature_localization_proxy(
    *,
    surface: Any,
    scan: Any,
    true_xy: np.ndarray,
    pred_xy: np.ndarray,
    fov_nm: float,
) -> tuple[float, float, int]:
    catalog = list(getattr(surface, "feature_catalog", ()))
    features = [item for item in catalog if item.get("kind") == "gaussian"]
    if not features:
        features = catalog
    errors: list[float] = []
    n_x = int(scan.acquisition_time_s.shape[1])
    n_y = int(scan.acquisition_time_s.shape[0])
    pitch = float(fov_nm) / float(n_x)
    for item in features:
        cx = float(item.get("center_x_nm", item.get("x_nm", float("nan"))))
        cy = float(item.get("center_y_nm", item.get("y_nm", float("nan"))))
        if not np.isfinite(cx) or not np.isfinite(cy):
            continue
        ix = int(np.clip(np.floor(cx / float(fov_nm) * n_x), 0, n_x - 1))
        iy = int(np.clip(np.floor(cy / float(fov_nm) * n_y), 0, n_y - 1))
        index = iy * n_x + ix
        error = np.asarray(pred_xy[index] - true_xy[index], dtype=float)
        errors.append(float(np.hypot(error[0], error[1])))
    if not errors:
        return float("nan"), float("nan"), 0
    rms = float(np.sqrt(np.mean(np.square(errors))))
    return rms, float(rms / pitch), len(errors)


def _selected_runs(
    project_root: Path,
    config: Phase3A2Config,
    selected_group_ids: Sequence[str],
) -> tuple[Phase3A2Runner, list[Phase3A2RunSpec]]:
    runner = Phase3A2Runner(project_root, mode="analysis", stage="3a2")
    instruments = build_phase3a2_instruments(
        runner.service,
        config,
        split="evaluation",
        n_instruments=int(config.modes["evaluation"].n_instruments),
    )
    assignment_rows = phase3a2_group_assignments(
        config,
        split="evaluation",
        instruments=instruments,
        n_groups=int(config.modes["evaluation"].n_groups),
    )
    by_id = {row["group_id"]: row for row in assignment_rows}
    by_instrument = {item.instrument_id: item for item in instruments}
    runs: list[Phase3A2RunSpec] = []
    for group_id in selected_group_ids:
        row = by_id[group_id]
        instrument = by_instrument[row["instrument_id"]]
        protocol_name = str(row["protocol_name"])
        program = runner.protocols[protocol_name]
        truth = make_phase3a2_truth(
            program,
            instrument,
            config,
            category="stable",
            level_name="stronger",
        )
        runs.append(
            Phase3A2RunSpec(
                group_id=group_id,
                run_id=f"{group_id}|stable|-|stronger|one",
                instrument_id=instrument.instrument_id,
                protocol_name=protocol_name,
                split="evaluation",
                category="stable",
                subcategory="",
                level_name="stronger",
                f_level_1_per_K=float(config.mismatch_levels["stronger"]),
                f_run_offset_1_per_K=0.0,
                truth=truth,
                seeds={
                    "temperature": int(row["temperature_seed"]),
                    "sample": int(row["sample_seed"]),
                    "reference": int(row["reference_seed"]),
                },
                prior_key=f"{instrument.instrument_id}|stronger",
                metadata={"application_subset": True},
            )
        )
    runner.instruments = instruments
    runner.run_specs = runs
    prior_table = pd.read_csv(
        project_root / "results" / "phase3a2" / "evaluation" / "prior_calibration.csv"
    )
    from .phase3a2_pipeline import Phase3A2PriorSummary

    runner.prior_table = {
        str(row["prior_key"]): Phase3A2PriorSummary(
            prior_key=str(row["prior_key"]),
            instrument_id=str(row["instrument_id"]),
            split=str(row["split"]),
            level_name=str(row["level_name"]),
            f_level_1_per_K=float(row["f_level_1_per_K"]),
            a_mean=float(row["a_mean"]),
            a_std=float(row["a_std"]),
            n_runs=int(row["n_runs"]),
            duration_s=float(row["duration_s"]),
            protocols=tuple(),
            run_ids=tuple(),
        )
        for _, row in prior_table.iterrows()
    }
    return runner, runs


def run_phase3a2_application(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    started = time.perf_counter()
    config = load_phase3a2_config(root / "configs" / "phase3a2.yaml")
    output_dir = root / "results" / "phase3a2" / "application"
    output_dir.mkdir(parents=True, exist_ok=True)
    # Pixel-equivalent table for every evaluation metric row.
    metrics = pd.read_csv(
        root / "results" / "phase3a2" / "evaluation" / "evaluation_metrics.csv"
    )
    n_pixels = int(config.application.get("image_scan_pixels", 192))
    rows_pixel: list[dict[str, Any]] = []
    for fov in config.application.get("fovs_nm", [100.0, 250.0, 500.0, 1000.0]):
        pitch = float(fov) / n_pixels
        selected = metrics[
            [
                "group_id",
                "run_id",
                "instrument_id",
                "protocol_name",
                "category",
                "subcategory",
                "level_name",
                "measurement_name",
                "measurement_role",
                "strategy",
                "pixel_rmse_xy_nm",
            ]
        ].copy()
        selected["fov_nm"] = float(fov)
        selected["pixel_pitch_nm"] = pitch
        selected["pixel_equivalent_error_px"] = selected["pixel_rmse_xy_nm"] / pitch
        rows_pixel.append(selected)
    pixel_frame = pd.concat(rows_pixel, ignore_index=True)
    pixel_frame.to_csv(output_dir / "pixel_equivalent_error.csv", index=False)

    selected_group_ids = [
        "a2_evaluation|G000|I0|P1",
        "a2_evaluation|G006|EVA_V1|P2",
        "a2_evaluation|G012|EVA_V2|P3",
        "a2_evaluation|G018|EVA_V3|P4",
    ]
    design = json.loads(
        (root / "results" / "phase3a2" / "design_frozen.json").read_text(encoding="utf-8")
    )
    selected_rule = str(design["selected_acceptance_rule"])
    runner, runs = _selected_runs(root, config, selected_group_ids)
    rule = runner.rules[selected_rule]
    methods = ["F0_nominal", "F1_prior", "F2_online_nominal", "F3_online_prior"]
    measurement_specs = [
        ("primary", config.measurement_primary),
        ("auxiliary", config.measurement_auxiliary),
    ]
    image_rows: list[dict[str, Any]] = []
    surface_rows: list[dict[str, Any]] = []
    example_saved = False
    fovs = [float(v) for v in config.application.get("fovs_nm", [100.0, 250.0, 500.0, 1000.0])]
    variants = [str(v) for v in config.application.get("feature_variants", ["nominal", "small", "large"])]
    surfaces = {
        (fov, variant): _application_surface(fov, variant)
        for fov in fovs
        for variant in variants
    }
    surface_gradients = {
        key: _surface_gradient(surface) for key, surface in surfaces.items()
    }
    for run in runs:
        inputs = runner._build_inputs(run)
        image_times = np.asarray(inputs.temperature_context["result"].time_s, dtype=float)
        image_times = image_times[
            (image_times >= config.t0_s - 1.0e-9)
            & (image_times <= config.t0_s + config.frame_time_s + 1.0e-9)
        ]
        theta_pixel = interpolate_theta(
            np.asarray(inputs.temperature_context["theta_t_grid"], dtype=float),
            np.asarray(inputs.temperature_context["result"].time_s, dtype=float),
            runner.pixel_times,
        )
        z_pixel = physical_increment(
            runner.service.models["M3"],
            np.asarray(inputs.temperature_context["theta_t0"], dtype=float),
            theta_pixel,
        )[:, 2]
        true_scan_base = runner.service._truth_scan(run)
        true_scans = {
            key: simulate_raster_scan(
                run.truth.drift_trajectory(),
                surface,
                runner.service.scan_config,
                runner.protocols[run.protocol_name],
            )
            for key, surface in surfaces.items()
        }
        true_pixel = np.asarray(true_scan_base.drift_nm, dtype=float).reshape(-1, 3)[:, :2]
        true_z = np.asarray(true_scan_base.drift_nm, dtype=float).reshape(-1, 3)[:, 2]
        theta_image = interpolate_theta(
            np.asarray(inputs.temperature_context["theta_t_grid"], dtype=float),
            np.asarray(inputs.temperature_context["result"].time_s, dtype=float),
            image_times,
        )
        z_image = physical_increment(
            runner.service.models["M3"],
            np.asarray(inputs.temperature_context["theta_t0"], dtype=float),
            theta_image,
        )[:, 2]
        for measurement_role, measurement_config in measurement_specs:
            measurement = runner._measurement(inputs, measurement_config)
            system = build_scalar_system(
                runner.decomposition,
                theta_times=np.asarray(inputs.temperature_context["result"].time_s, dtype=float),
                theta=np.asarray(inputs.temperature_context["theta_t_grid"], dtype=float),
                history=measurement.a1_history,
                t0_s=config.t0_s,
            )
            prior_a = float(runner.prior_table[run.prior_key].a_mean)
            prior_std = float(config.adaptation.get("a_prior_std", 0.5))
            base_f2 = fit_scalar_base(system, prior_a_mean=1.0, prior_a_std=prior_std)
            base_f3 = fit_scalar_base(system, prior_a_mean=prior_a, prior_a_std=prior_std)
            result_f2 = apply_adaptation_rule(
                base_f2, rule=rule, measurement_summary=measurement.summary
            )
            result_f3 = apply_adaptation_rule(
                base_f3, rule=rule, measurement_summary=measurement.summary
            )
            for method in methods:
                pred_xy_image = np.asarray(
                    forecast_strategy(
                        runner.service,
                        runner.decomposition,
                        inputs.temperature_context,
                        measurement,
                        strategy=method,
                        query_times_s=image_times,
                        t0_s=config.t0_s,
                        prior_a=prior_a,
                        f2_result=result_f2,
                        f3_result=result_f3,
                    ),
                    dtype=float,
                )[:, :2]
                pred_xy_pixel = np.asarray(
                    forecast_strategy(
                        runner.service,
                        runner.decomposition,
                        inputs.temperature_context,
                        measurement,
                        strategy=method,
                        query_times_s=runner.pixel_times,
                        t0_s=config.t0_s,
                        prior_a=prior_a,
                        f2_result=result_f2,
                        f3_result=result_f3,
                    ),
                    dtype=float,
                )[:, :2]
                if not np.isfinite(pred_xy_image).all() or not np.isfinite(pred_xy_pixel).all():
                    continue
                for fov in fovs:
                    for variant in variants:
                        surface = surfaces[(fov, variant)]
                        true_scan = true_scans[(fov, variant)]
                        pitch = float(fov) / float(n_pixels)
                        trajectory = _predict_trajectory(image_times, pred_xy_image, z_image)
                        predicted_scan = simulate_raster_scan(
                            trajectory,
                            surface,
                            runner.service.scan_config,
                            runner.protocols[run.protocol_name],
                        )
                        image_rmse = float(
                            np.sqrt(
                                np.mean(
                                    (
                                        predicted_scan.image_xyz_nm[true_scan.valid_mask]
                                        - true_scan.image_xyz_nm[true_scan.valid_mask]
                                    )
                                    ** 2
                                )
                            )
                        )
                        z_rmse = float(np.sqrt(np.mean((z_pixel - true_z) ** 2)))
                        feature_nm, feature_px, n_features = _feature_localization_proxy(
                            surface=surface,
                            scan=true_scan,
                            true_xy=true_pixel,
                            pred_xy=pred_xy_pixel,
                            fov_nm=float(fov),
                        )
                        gradient = surface_gradients[(fov, variant)]
                        pixel_equivalent = float(
                            np.sqrt(np.mean(np.sum((pred_xy_pixel - true_pixel) ** 2, axis=1)))
                            / pitch
                        )
                        image_rows.append(
                            {
                                "group_id": run.group_id,
                                "run_id": run.run_id,
                                "instrument_id": run.instrument_id,
                                "protocol_name": run.protocol_name,
                                "measurement_role": measurement_role,
                                "measurement_name": measurement_config.name,
                                "method": method,
                                "fov_nm": float(fov),
                                "pixel_pitch_nm": float(pitch),
                                "feature_variant": str(variant),
                                "mean_surface_gradient": float(gradient),
                                "image_rmse_nm": image_rmse,
                                "z_rmse_m3_fallback_nm": z_rmse,
                                "feature_localization_proxy_nm": float(feature_nm),
                                "feature_localization_proxy_px": float(feature_px),
                                "n_features": int(n_features),
                                "pixel_equivalent_error_px": pixel_equivalent,
                            }
                        )
                        if (
                            not example_saved
                            and run.group_id == selected_group_ids[0]
                            and measurement_role == "primary"
                            and method == "F2_online_nominal"
                            and abs(float(fov) - 1000.0) < 1.0e-9
                            and variant == "nominal"
                        ):
                            np.savez(
                                output_dir / "image_example.npz",
                                true_image=true_scan.image_xyz_nm,
                                predicted_image=predicted_scan.image_xyz_nm,
                                fov_nm=float(fov),
                                pixel_pitch_nm=float(pitch),
                                group_id=run.group_id,
                                method=method,
                                measurement_role=measurement_role,
                            )
                            example_saved = True
    image_frame = pd.DataFrame(image_rows)
    image_frame.to_csv(output_dir / "image_metrics.csv", index=False)
    surface_rows = (
        image_frame[
            [
                "fov_nm",
                "pixel_pitch_nm",
                "feature_variant",
                "mean_surface_gradient",
            ]
        ]
        .drop_duplicates()
        .sort_values(["fov_nm", "feature_variant"])
        .to_dict(orient="records")
    )
    pd.DataFrame(surface_rows).to_csv(output_dir / "surface_metrics.csv", index=False)
    summary = {
        "phase": "3A.2",
        "status": "application_metrics_completed",
        "selected_groups": selected_group_ids,
        "methods": methods,
        "fovs_nm": list(config.application.get("fovs_nm", [100.0, 250.0, 500.0, 1000.0])),
        "feature_variants": list(config.application.get("feature_variants", ["nominal", "small", "large"])),
        "n_image_rows": int(len(image_frame)),
        "mean_image_rmse_nm": float(image_frame["image_rmse_nm"].mean())
        if not image_frame.empty
        else float("nan"),
        "mean_z_rmse_m3_fallback_nm": float(image_frame["z_rmse_m3_fallback_nm"].mean())
        if not image_frame.empty
        else float("nan"),
        "mean_feature_localization_proxy_nm": float(
            image_frame["feature_localization_proxy_nm"].mean()
        )
        if not image_frame.empty
        else float("nan"),
        "note": (
            "Pixel-equivalent lateral displacement is a conversion using FOV/n_x; "
            "it is not an image-registration accuracy claim. Image predictions use "
            "the declared M3 Z fallback because Z is never observed. Feature "
            "localization is a displacement proxy at reference feature centers."
        ),
        "sealed_protocols_accessed": False,
        "neural_network_trained": False,
        "runtime_s": float(time.perf_counter() - started),
    }
    (output_dir / "application_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
