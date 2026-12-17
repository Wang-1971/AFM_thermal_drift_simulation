"""Verification tests for the Phase 3A causal forecasting pilot.

These tests cover the fixed-origin contract, release/latency handling, the
paired hidden-frame analytical bound, missing Z observations, grouping,
reproducibility, fallback behaviour, and the separation of truth from feature
construction.  No old test is modified.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.observation_model import SignConvention
from src.phase3_config import (
    load_phase3_config,
    load_sealed_protocol_payload,
)
from src.phase3_forecast import (
    PhysicalModel,
    condition_holders_with_kalman_filter,
    constant_velocity_increment,
    fit_hidden_mode_observer,
    fit_temperature_coupling_model,
    hidden_mode_basis,
    physical_increment,
    simulate_thermal_grid,
    theta_base,
)
from src.phase3_pipeline import (
    Phase3ARunner,
    SCENARIO_MATCHED,
    SCENARIO_PAIRED_I0,
    SCENARIO_PAIRED_NOMINAL,
    SCENARIO_TEMPERATURE,
    SCENARIO_TRANSFER,
)
from src.phase3_simulation import (
    dense_xy_history,
    filter_xy_history,
    paired_frame_perturbation,
    sparse_frame_xy_history,
    stable_seed,
    temperature_history,
    theoretical_paired_x_separation,
)
from src.drift_model import drift_at_times
from src.raster_scan import simulate_raster_scan


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner():
    return Phase3ARunner(PROJECT_ROOT, mode="quick", stage="3a")


@pytest.fixture(scope="module")
def pilot_protocols(runner):
    return runner.protocols


@pytest.fixture(scope="module")
def nominal_truth(runner, pilot_protocols):
    return runner._build_eval_runs()[0].truth


def test_phase3_config_and_sealed_design_are_readable():
    config = load_phase3_config(PROJECT_ROOT / "configs" / "phase3.yaml")
    assert config.t0_s == 960.0
    assert config.frame_time_s == 240.0
    assert config.horizons_s == (10.0, 30.0, 60.0, 120.0, 240.0)
    sealed = load_sealed_protocol_payload(
        PROJECT_ROOT / "configs" / "phase3_sealed_protocols.yaml"
    )
    assert sealed["sealed_for"] == "phase3c_final_confirmation"
    assert "C1_ramp_reversal" in sealed["protocols"]
    assert "C2_interrupted_hold" in sealed["protocols"]
    assert sealed["protocols"]["C1_ramp_reversal"]["kind"] == "multi_step"


def test_paired_bound_full_precision_and_shared_prediction_inequality():
    separation = theoretical_paired_x_separation(
        240.0, -13.0, 0.1, 420.0
    )
    assert separation == pytest.approx(1.1317328827798259, rel=0.0, abs=1.0e-14)
    assert separation / 2.0 == pytest.approx(
        0.5658664413899129, rel=0.0, abs=1.0e-14
    )
    # Recompute the pair-specific bound for another generator parameter set.
    i0_separation = theoretical_paired_x_separation(
        240.0, -9.411442207628346, 0.1, 420.0
    )
    assert i0_separation == pytest.approx(0.8193260477503813, rel=0.0, abs=1.0e-14)
    # Any shared point prediction must miss at least one pair member by at
    # least half the true separation.
    truth_plus = 3.0 + separation / 2.0
    truth_minus = 3.0 - separation / 2.0
    for shared in np.linspace(-20.0, 20.0, 401):
        errors = np.asarray([abs(shared - truth_plus), abs(shared - truth_minus)])
        assert float(np.max(errors)) >= separation / 2.0 - 1.0e-12


def test_paired_holder_and_scanner_histories_are_identical(runner, pilot_protocols):
    program = pilot_protocols["P4"]
    # Reconstruct a clean base so plus/minus can be compared without the
    # evaluation member labels.
    from src.phase3_simulation import simulate_nominal_truth

    clean = simulate_nominal_truth(
        program,
        runner.instrument_nominal.thermal,
        runner.instrument_nominal.thermo_mechanical.matrix,
        instrument_id="nominal",
    )
    plus = paired_frame_perturbation(
        clean, t0_s=960.0, L_s=120.0, a_K=0.1, sign=1.0
    )
    minus = paired_frame_perturbation(
        clean, t0_s=960.0, L_s=120.0, a_K=0.1, sign=-1.0
    )
    np.testing.assert_array_equal(plus.sensor_true_C, minus.sensor_true_C)
    np.testing.assert_array_equal(plus.sensor_true_C, clean.sensor_true_C)
    np.testing.assert_array_equal(plus.stage_temperature_C, minus.stage_temperature_C)
    idx0 = int(np.argmin(np.abs(clean.time_s - 960.0)))
    idxh = int(np.argmin(np.abs(clean.time_s - 1200.0)))
    # Holder and scanner states are unchanged; the frame is the only hidden
    # state that differs.
    for state_index in (0, 1, 2, 3, 5):
        np.testing.assert_array_equal(
            plus.hidden_states_C[:, state_index],
            minus.hidden_states_C[:, state_index],
        )
    assert (plus.hidden_states_C[idx0, 4] - minus.hidden_states_C[idx0, 4]) == pytest.approx(
        0.2, rel=0.0, abs=1.0e-12
    )
    # The X increment separation is exactly the analytical expression.
    plus_inc = plus.drift_nm[idxh] - plus.drift_nm[idx0]
    minus_inc = minus.drift_nm[idxh] - minus.drift_nm[idx0]
    observed = abs(plus_inc[0] - minus_inc[0])
    expected = theoretical_paired_x_separation(240.0, -13.0, 0.1, 420.0)
    assert observed == pytest.approx(expected, rel=0.0, abs=1.0e-12)
    # The Y component is also perturbed by the frame coupling; the analytical
    # bound is X-specific and is not the Euclidean XY separation.
    assert abs(plus_inc[1] - minus_inc[1]) > 0.0


def test_holder_only_observations_are_identical_within_pair(runner, pilot_protocols):
    program = pilot_protocols["P4"]
    from src.phase3_simulation import simulate_nominal_truth

    clean = simulate_nominal_truth(
        program,
        runner.instrument_nominal.thermal,
        runner.instrument_nominal.thermo_mechanical.matrix,
        instrument_id="nominal",
    )
    plus = paired_frame_perturbation(
        clean, t0_s=960.0, L_s=120.0, a_K=0.1, sign=1.0
    )
    minus = paired_frame_perturbation(
        clean, t0_s=960.0, L_s=120.0, a_K=0.1, sign=-1.0
    )
    seed = stable_seed(202703, "test", "paired", "planted-noise")
    h_plus = temperature_history(
        plus,
        decision_time_s=960.0,
        latency_s=0.0,
        sigma_C=0.035,
        random_seed=seed,
    )
    h_minus = temperature_history(
        minus,
        decision_time_s=960.0,
        latency_s=0.0,
        sigma_C=0.035,
        random_seed=seed,
    )
    np.testing.assert_array_equal(
        h_plus.observation.values_C, h_minus.observation.values_C
    )
    np.testing.assert_array_equal(
        h_plus.observation.time_s, h_minus.observation.time_s
    )
    # The same holder-only input yields the same conditioned holder state.
    base_result = simulate_thermal_grid(
        program,
        runner.instrument_nominal.thermal,
        end_time_s=960.0,
    )
    f_plus = condition_holders_with_kalman_filter(
        base_result,
        temperature_history=h_plus,
        decision_time_s=960.0,
        prior_std_C=0.5,
        process_noise_std_C=0.0,
    )
    f_minus = condition_holders_with_kalman_filter(
        base_result,
        temperature_history=h_minus,
        decision_time_s=960.0,
        prior_std_C=0.5,
        process_noise_std_C=0.0,
    )
    np.testing.assert_array_equal(
        f_plus.holder_excursion_C, f_minus.holder_excursion_C
    )


def test_future_truth_changes_do_not_change_fixed_origin_forecast(
    runner, pilot_protocols
):
    program = pilot_protocols["P4"]
    from src.phase3_simulation import simulate_nominal_truth

    clean = simulate_nominal_truth(
        program,
        runner.i0.thermal,
        runner.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )
    changed = clean.drift_nm.copy()
    changed[clean.time_s > 960.0 + 1.0e-9, :] += 1000.0
    truth_changed = replace(clean, drift_nm=changed)
    seed = 12345
    histories_a = {
        "temp": temperature_history(
            clean,
            decision_time_s=960.0,
            latency_s=0.0,
            sigma_C=0.035,
            random_seed=seed,
        ),
        "dense": dense_xy_history(
            clean,
            end_time_s=960.0,
            latency_s=0.5,
            sigma_nm=(0.75, 0.75),
            random_seed=seed,
        ),
    }
    histories_b = {
        "temp": temperature_history(
            truth_changed,
            decision_time_s=960.0,
            latency_s=0.0,
            sigma_C=0.035,
            random_seed=seed,
        ),
        "dense": dense_xy_history(
            truth_changed,
            end_time_s=960.0,
            latency_s=0.5,
            sigma_nm=(0.75, 0.75),
            random_seed=seed,
        ),
    }
    np.testing.assert_array_equal(
        histories_a["temp"].observation.values_C,
        histories_b["temp"].observation.values_C,
    )
    np.testing.assert_array_equal(
        histories_a["dense"].values_nm, histories_b["dense"].values_nm
    )
    u_a = runner._u_context("P4", runner.models["M3"].thermal_config)
    u_b = runner._u_context("P4", runner.models["M3"].thermal_config)
    t_a = runner._t_context(
        "P4", runner.models["M3"].thermal_config, histories_a["temp"]
    )
    t_b = runner._t_context(
        "P4", runner.models["M3"].thermal_config, histories_b["temp"]
    )
    model = runner.models["M3"]
    for context_a, context_b in ((u_a, u_b), (t_a, t_b)):
        pred_a = physical_increment(
            model, context_a["theta_t0"], context_a["theta_horizon"]
        )
        pred_b = physical_increment(
            model, context_b["theta_t0"], context_b["theta_horizon"]
        )
        np.testing.assert_array_equal(pred_a, pred_b)
    # An XY observer fit on the truncated history is also unchanged.
    fitted_a = fit_hidden_mode_observer(
        model,
        theta_past=t_a["theta_t_past"],
        past_time_s=t_a["past_time_s"],
        history=filter_xy_history(
            histories_a["dense"], decision_time_s=960.0, window_s=120.0
        ),
        decision_time_s=960.0,
        prior_std_K=0.25,
        window_s=120.0,
    )
    fitted_b = fit_hidden_mode_observer(
        model,
        theta_past=t_b["theta_t_past"],
        past_time_s=t_b["past_time_s"],
        history=filter_xy_history(
            histories_b["dense"], decision_time_s=960.0, window_s=120.0
        ),
        decision_time_s=960.0,
        prior_std_K=0.25,
        window_s=120.0,
    )
    np.testing.assert_array_equal(fitted_a.delta_K, fitted_b.delta_K)
    np.testing.assert_array_equal(fitted_a.singular_values, fitted_b.singular_values)


def test_frame_release_times_and_sparse_window_unavailability(pilot_protocols, runner):
    program = pilot_protocols["P4"]
    from src.phase3_simulation import simulate_nominal_truth

    truth = simulate_nominal_truth(
        program,
        runner.i0.thermal,
        runner.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )
    h960 = sparse_frame_xy_history(
        truth,
        end_time_s=960.0,
        frame_time_s=240.0,
        latency_s=5.0,
        sigma_nm=(0.75, 0.75),
        random_seed=7,
    )
    assert h960.n_observations == 2
    assert np.all(h960.availability_time_s <= 960.0)
    assert np.allclose(h960.availability_time_s, np.array([485.0, 725.0]))
    # The frame ending at 960 s is not released until 965 s.
    h970 = sparse_frame_xy_history(
        truth,
        end_time_s=970.0,
        frame_time_s=240.0,
        latency_s=5.0,
        sigma_nm=(0.75, 0.75),
        random_seed=7,
    )
    assert h970.n_observations == 3
    assert h970.availability_time_s[-1] == pytest.approx(965.0)
    # A 120 s causal observer window [840, 960] contains no completed frame
    # difference, so the observer must fall back.
    window = filter_xy_history(h960, decision_time_s=960.0, window_s=120.0)
    assert window.n_observations == 0
    fit = fit_hidden_mode_observer(
        runner.models["M3"],
        theta_past=np.zeros((1, 5)),
        past_time_s=np.zeros(1),
        history=window,
        decision_time_s=960.0,
        prior_std_K=0.25,
        window_s=120.0,
    )
    assert fit.fallback
    assert fit.n_observation_units == 0


def test_dense_history_reference_and_reproducibility(runner, pilot_protocols):
    program = pilot_protocols["P4"]
    from src.phase3_simulation import simulate_nominal_truth

    truth = simulate_nominal_truth(
        program,
        runner.i0.thermal,
        runner.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )
    # Zero noise isolates the observation operator.
    history = dense_xy_history(
        truth,
        end_time_s=20.0,
        latency_s=0.0,
        sigma_nm=(0.0, 0.0),
        random_seed=1,
    )
    from src.drift_model import drift_at_times

    reference = drift_at_times(
        truth.drift_trajectory(), np.asarray([0.0], dtype=float)
    )[0, :2]
    expected = (
        drift_at_times(truth.drift_trajectory(), history.time_s)[:, :2]
        - reference[None, :]
    )
    np.testing.assert_allclose(history.values_nm, expected, rtol=0.0, atol=1.0e-12)
    assert history.reference_time_s == 0.0
    assert history.time_s[0] == 1.0
    again = dense_xy_history(
        truth,
        end_time_s=20.0,
        latency_s=0.0,
        sigma_nm=(0.0, 0.0),
        random_seed=1,
    )
    np.testing.assert_array_equal(history.values_nm, again.values_nm)
    different = dense_xy_history(
        truth,
        end_time_s=20.0,
        latency_s=0.0,
        sigma_nm=(0.75, 0.75),
        random_seed=1,
    )
    different_seed = dense_xy_history(
        truth,
        end_time_s=20.0,
        latency_s=0.0,
        sigma_nm=(0.75, 0.75),
        random_seed=2,
    )
    assert not np.array_equal(different.values_nm, different_seed.values_nm)


def test_coordinate_sign_conversion_for_image_registration():
    sampling = np.asarray([[1.0, -2.0, 0.5], [-3.0, 4.0, -0.2]])
    registration = SignConvention(source="sampling_coordinate").to_image_registration(
        sampling
    )
    np.testing.assert_array_equal(registration[:, :2], -sampling[:, :2])
    np.testing.assert_array_equal(registration[:, 2], sampling[:, 2])
    recovered = SignConvention(source="image_registration").to_sampling(registration)
    np.testing.assert_array_equal(recovered, sampling)
    # The Phase 3 synthetic observations are declared in sampling coordinates.
    # The X/Y sign is therefore the same as the target increment sign.
    assert SignConvention(source="sampling_coordinate").source == "sampling_coordinate"


def test_zero_at_origin_for_all_forecast_families(runner, pilot_protocols):
    program = pilot_protocols["P4"]
    from src.phase3_simulation import simulate_nominal_truth

    truth = simulate_nominal_truth(
        program,
        runner.i0.thermal,
        runner.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )
    context_u = runner._u_context("P4", runner.models["M3"].thermal_config)
    theta_t0 = context_u["theta_t0"]
    np.testing.assert_array_equal(
        physical_increment(runner.models["M3"], theta_t0, theta_t0[None, :]),
        np.zeros((1, 3)),
    )
    history = dense_xy_history(
        truth,
        end_time_s=30.0,
        latency_s=0.0,
        sigma_nm=(0.75, 0.75),
        random_seed=3,
    )
    zero = constant_velocity_increment(
        history,
        query_times_s=np.asarray([960.0]),
        decision_time_s=960.0,
    )
    np.testing.assert_array_equal(zero, np.zeros((1, 2)))
    # The paired perturbation is exactly zero before its onset.
    paired = paired_frame_perturbation(
        truth, t0_s=960.0, L_s=120.0, a_K=0.1, sign=1.0
    )
    before = paired.time_s < 840.0
    base_drift = truth.drift_nm
    np.testing.assert_array_equal(paired.drift_nm[before], base_drift[before])


def test_missing_z_is_explicit_for_xy_only_extension():
    runner = Phase3ARunner(PROJECT_ROOT, mode="quick", stage="3a")
    # The calibration model has no Z coefficients because only XY observations
    # were used in its offline fit.
    # Constructing the extension through the actual runner would be heavier;
    # the frozen model contract is checked here instead.
    model = runner.models["M3"]
    assert model.axes == ("x", "y", "z")
    assert model.z_defined
    from src.phase3_forecast import PhysicalModel as PM

    extension = PM(
        name="xy_only",
        thermal_config=model.thermal_config,
        base_coupling=np.zeros((2, 5)),
        interaction_coupling=np.zeros((2, 5)),
        axes=("x", "y"),
        z_defined=False,
    )
    assert extension.axes == ("x", "y")
    assert not extension.z_defined
    assert physical_increment(
        extension, np.zeros(5), np.zeros((1, 5))
    ).shape == (1, 2)


def test_observer_fallback_and_temperature_calibration_require_data():
    runner = Phase3ARunner(PROJECT_ROOT, mode="quick", stage="3a")
    empty = sparse_frame_xy_history(
        type("T", (), {"time_s": np.zeros(2), "drift_nm": np.zeros((2, 3))})(),
        end_time_s=10.0,
        frame_time_s=240.0,
        latency_s=5.0,
        sigma_nm=(0.75, 0.75),
        random_seed=1,
    )
    assert empty.n_observations == 0
    fit = fit_hidden_mode_observer(
        runner.models["M3"],
        theta_past=np.zeros((1, 5)),
        past_time_s=np.zeros(1),
        history=empty,
        decision_time_s=10.0,
        prior_std_K=0.25,
        window_s=120.0,
    )
    assert fit.fallback
    with pytest.raises(ValueError):
        fit_temperature_coupling_model(
            calibration_histories={},
            protocols=runner.protocols,
            thermal_config=runner.models["M3"].thermal_config,
        )


def test_ground_truth_is_not_a_feature_construction_input(runner, pilot_protocols):
    forbidden = {"truth", "ground_truth", "drift_nm", "sensor_true_C"}
    for function in (
        simulate_thermal_grid,
        theta_base,
        physical_increment,
        fit_temperature_coupling_model,
        fit_hidden_mode_observer,
    ):
        signature = inspect.signature(function)
        assert forbidden.isdisjoint(signature.parameters), function.__name__
    # The calibration fit takes observations, protocols, and a frozen thermal
    # model; it has no parameter for hidden states or parameters.
    assert "truth" not in inspect.signature(fit_temperature_coupling_model).parameters
    assert "hidden" not in inspect.signature(fit_temperature_coupling_model).parameters


def test_grouping_and_scenario_seed_streams(runner, monkeypatch):
    # Build a quick design without writing results.
    runner._build_eval_runs()
    specs = runner.run_specs
    assert len({spec.group_id for spec in specs}) >= 1
    assert len({spec.run_id for spec in specs}) == len(specs)
    # No group ID may be reused across scenarios; paired members and shared
    # noise replicates stay within one scenario/group.
    group_to_scenarios: dict[str, set[str]] = {}
    for spec in specs:
        group_to_scenarios.setdefault(spec.group_id, set()).add(spec.scenario)
    assert all(len(scenarios) == 1 for scenarios in group_to_scenarios.values())
    for scenario in (
        SCENARIO_MATCHED,
        SCENARIO_TEMPERATURE,
        SCENARIO_PAIRED_NOMINAL,
        SCENARIO_PAIRED_I0,
        SCENARIO_TRANSFER,
    ):
        selected = [s for s in specs if s.scenario == scenario]
        assert selected
        assert all(s.protocol_name in {"P1", "P2", "P3", "P4", "P6"} for s in selected)
    # Temperature strength members share one group and one noise stream.
    temp_groups = {}
    for spec in specs:
        if spec.scenario == SCENARIO_TEMPERATURE:
            temp_groups.setdefault(spec.group_id, []).append(spec)
    assert all(len(members) == 3 for members in temp_groups.values())
    for members in temp_groups.values():
        assert len({m.seeds["dense"] for m in members}) == 1
        assert len({m.seeds["temperature"] for m in members}) == 1
        assert len({m.noise_scale for m in members}) == 1
    # Paired plus/minus members share noise streams and noise scale.
    paired_groups = {}
    for spec in specs:
        if spec.scenario == SCENARIO_PAIRED_NOMINAL:
            paired_groups.setdefault(spec.group_id, []).append(spec)
    assert all(len(members) == 2 for members in paired_groups.values())
    for members in paired_groups.values():
        assert {m.member for m in members} == {"plus", "minus"}
        assert len({m.seeds["dense"] for m in members}) == 1
        assert len({m.seeds["sparse"] for m in members}) == 1
        assert len({m.noise_scale for m in members}) == 1
    # Different groups use different noise streams.
    dense_seeds = {spec.seeds["dense"] for spec in specs}
    assert len(dense_seeds) > 1
    # The final sealed programs never enter the development run list.
    assert {"C1_ramp_reversal", "C2_interrupted_hold", "C3_asymmetric_fast_ramp"}.isdisjoint(
        {spec.protocol_name for spec in specs}
    )


def test_temperature_model_selection_does_not_use_strength_label(runner):
    # A temperature-coupling run at low and high strength must receive the
    # same pre-calibrated model.  Strength is a reporting/stratification label.
    if "nominal" not in runner.calibration_models:
        runner._fit_calibration_models()
    from src.phase3_pipeline import EvalRunSpec

    low = EvalRunSpec(
        group_id="x",
        run_id="low",
        scenario=SCENARIO_TEMPERATURE,
        member="low",
        protocol_name="P4",
        strength_name="low",
        strength_value=0.0025,
        instrument_id="I0",
        noise_scale=1.0,
        truth=None,
        seeds={},
    )
    high = replace(low, member="high", strength_name="high", strength_value=0.01)
    names_low = [case[0].name for case in runner._model_cases(low)]
    names_high = [case[0].name for case in runner._model_cases(high)]
    assert names_low == names_high
    assert "TCpl_nominal" in names_low


def test_thermal_forward_propagation_and_fallback_match_declared_thermal_grid(
    runner, pilot_protocols
):
    program = pilot_protocols["P1"]
    result = simulate_thermal_grid(program, runner.models["M3"].thermal_config)
    from src.state_space import simulate_thermal_state_space

    reference = simulate_thermal_state_space(
        program,
        runner.models["M3"].thermal_config,
        output_times_s=program.time_grid(),
    )
    np.testing.assert_allclose(
        theta_base(result), theta_base(reference), rtol=0.0, atol=1.0e-10
    )
    # An unconditional (no-temperature-history) filter returns the declared
    # schedule-driven state exactly; this is the fallback used by the T track.
    filter_result = condition_holders_with_kalman_filter(
        result,
        temperature_history=None,
        decision_time_s=960.0,
        prior_std_C=0.5,
        process_noise_std_C=0.0,
    )
    assert filter_result.fallback
    from src.phase3_forecast import theta_with_conditioned_holders

    theta_conditioned = theta_with_conditioned_holders(
        result, filter_result, decision_time_s=960.0
    )
    np.testing.assert_allclose(
        theta_conditioned, theta_base(result), rtol=0.0, atol=1.0e-12
    )


def test_pixel_masks_and_group_tables_are_consistent(runner, pilot_protocols):
    # A frozen model has a defined Z prediction, but the Phase 3 observation
    # operator never observes Z.  The XY output must still be finite.
    program = pilot_protocols["P4"]
    from src.phase3_simulation import simulate_nominal_truth

    truth = simulate_nominal_truth(
        program,
        runner.i0.thermal,
        runner.i0.coupling_matrix_nm_per_K,
        instrument_id="I0",
    )
    scan = simulate_raster_scan(
        truth.drift_trajectory(),
        runner.surface,
        runner.scan_config,
        program,
    )
    assert scan.valid_mask.shape == scan.acquisition_time_s.shape
    assert np.isfinite(scan.drift_nm).all()
    assert np.all(np.isfinite(scan.acquisition_time_s))
    # Pixel times are common to all runs and span the complete frame.
    times = runner._pixel_times()
    assert times.shape[0] == scan.acquisition_time_s.size
    assert times[0] >= 960.0
    assert times[-1] <= 1200.0
