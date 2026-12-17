"""Causal synthetic generation for the Phase 3A forecasting pilot.

The module reuses the Phase 1/2 thermal generator, mismatch mechanism, raster
engine, and observation conventions.  The new code adds only:

* fixed-origin development runs grouped for paired comparisons;
* dense and delayed frame-level relative-XY increment histories;
* paired hidden-frame perturbations constructed from the linear thermal model;
* manifest/seed helpers.

All histories contain only observations.  Ground truth is kept in separate
objects and is never accepted by the Phase 3 forecast or calibration functions.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from .configuration import (
    InstrumentConfigs,
    load_instrument_configs,
    load_scan_config,
)
from .observation_model import TemperatureObservation, frame_average_timeseries
from .phase2_protocols import build_benchmark_protocols, load_phase2_protocols_yaml
from .raster_scan import ScanConfig
from .synthetic_benchmark import (
    GroundTruthInstrument,
    GroundTruthRun,
    ModelMismatchConfig,
    SyntheticBenchmarkConfig,
    build_synthetic_instruments,
    simulate_ground_truth,
)
from .thermal_model import ThermalConfig


AXIS_XY: tuple[str, str] = ("x", "y")


def stable_seed(*parts: Any) -> int:
    """Stable 63-bit seed from a namespaced tuple of identifiers."""

    payload = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def _phase2_benchmark_config(project_root: Path) -> SyntheticBenchmarkConfig:
    with (project_root / "configs" / "phase2_calibration.yaml").open(
        "r", encoding="utf-8"
    ) as handle:
        payload = yaml.safe_load(handle) or {}
    raw = payload.get("benchmark", {})
    return SyntheticBenchmarkConfig(
        random_seed=int(raw.get("random_seed", 202601)),
        n_instruments=int(raw.get("n_instruments", 3)),
        primary_instrument_id=str(raw.get("primary_instrument_id", "I0")),
        perturb_hidden_in_nuisance_instruments=bool(
            raw.get("perturb_hidden_in_nuisance_instruments", True)
        ),
        tau_holder_multiplier_range=tuple(
            float(v) for v in raw.get("tau_holder_multiplier_range", (0.5, 2.0))
        ),
        coupling_multiplier_range=tuple(
            float(v) for v in raw.get("coupling_multiplier_range", (0.7, 1.3))
        ),
        tau_hidden_multiplier_range=tuple(
            float(v) for v in raw.get("tau_hidden_multiplier_range", (0.5, 2.0))
        ),
        gain_multiplier_range=tuple(
            float(v) for v in raw.get("gain_multiplier_range", (0.8, 1.2))
        ),
        temperature_noise_std_C=float(raw.get("temperature_noise_std_C", 0.035)),
        drift_noise_std_nm=tuple(
            float(v) for v in raw.get("drift_noise_std_nm", (0.75, 0.75, 0.20))
        ),
        noise_levels=tuple(
            (str(k), float(v)) for k, v in raw.get("noise_levels", {}).items()
        ),
        mismatch_mechanisms=tuple(
            str(v) for v in raw.get("mismatch_mechanisms", ())
        ),
    )


@dataclass(frozen=True)
class Phase3Instruments:
    """Nominal parameters plus the Phase 2 primary instrument and transfer set."""

    nominal: InstrumentConfigs
    phase2_primary: GroundTruthInstrument
    transfer: Mapping[str, GroundTruthInstrument]


def build_phase3_instruments(
    project_root: str | Path,
    *,
    transfer_instruments: Sequence[str],
    transfer_seed: int,
) -> Phase3Instruments:
    """Load named synthetic instruments with independent seed namespaces."""

    root = Path(project_root).resolve()
    nominal = load_instrument_configs(root / "configs" / "instrument.yaml")
    phase2_cfg = _phase2_benchmark_config(root)
    phase2_all = build_synthetic_instruments(nominal, phase2_cfg)
    primary = phase2_all[phase2_cfg.primary_instrument_id]

    # Transfer instruments are a fresh draw.  They are never used for fitting in
    # the same-instrument estimand.  I0 of this fresh draw is deliberately not
    # used; only the requested transfer identifiers are retained.
    transfer_cfg = replace(
        phase2_cfg,
        random_seed=int(transfer_seed),
        n_instruments=max(3, len(transfer_instruments) + 1),
    )
    transfer_all = build_synthetic_instruments(nominal, transfer_cfg)
    transfer = {}
    for name in transfer_instruments:
        if name not in transfer_all:
            raise ValueError(f"Transfer instrument {name!r} was not generated")
        transfer[str(name)] = transfer_all[str(name)]
    return Phase3Instruments(
        nominal=nominal,
        phase2_primary=primary,
        transfer=transfer,
    )


@dataclass
class XYHistory:
    """Past relative-XY measurements and their release metadata.

    Values are in the sampling coordinate system used by the forward model and
    the forecast target.  Each row is a displacement relative to a declared
    reference: instantaneous samples for the dense diagnostic, or frame means
    relative to a reference frame for the sparse delayed case.  ``time_s`` is
    the sample or frame-midpoint timestamp; release is controlled by
    ``availability_time_s``.  No 240 s frame is ever treated as a 1 Hz stream.
    """

    time_s: np.ndarray
    availability_time_s: np.ndarray
    values_nm: np.ndarray
    sigma_nm: np.ndarray
    mask: np.ndarray
    axes: tuple[str, str]
    cadence: str
    mode: str
    reference_time_s: float
    reference_is_frame_mean: bool = False
    frame_start_s: np.ndarray | None = None
    frame_end_s: np.ndarray | None = None
    reference_frame_start_s: float | None = None
    reference_frame_end_s: float | None = None
    reference_policy: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time_s = np.asarray(self.time_s, dtype=float)
        self.availability_time_s = np.asarray(self.availability_time_s, dtype=float)
        self.values_nm = np.asarray(self.values_nm, dtype=float)
        self.sigma_nm = np.asarray(self.sigma_nm, dtype=float)
        self.mask = np.asarray(self.mask, dtype=bool)
        n = self.time_s.size
        if self.values_nm.shape != (n, 2) or self.sigma_nm.shape != (n, 2):
            raise ValueError("XYHistory values and sigma must have shape (n, 2)")
        if self.mask.shape != (n, 2):
            raise ValueError("XYHistory mask must have shape (n, 2)")
        if self.availability_time_s.shape != (n,):
            raise ValueError(f"availability_time_s must have shape ({n},)")
        self.axes = tuple(str(a) for a in self.axes)
        if self.axes != AXIS_XY:
            raise ValueError("Phase 3A relative-XY histories must contain exactly X and Y")
        if self.mode not in {"instantaneous_relative", "frame_relative"}:
            raise ValueError("Unsupported XY history mode")
        if self.mode == "frame_relative":
            if self.frame_start_s is None or self.frame_end_s is None:
                raise ValueError("Frame-relative histories require current frame bounds")
            for name in ("frame_start_s", "frame_end_s"):
                arr = np.asarray(getattr(self, name), dtype=float)
                if arr.shape != (n,):
                    raise ValueError(f"{name} must have shape ({n},)")
                object.__setattr__(self, name, arr)
            if not self.reference_is_frame_mean:
                raise ValueError("Frame-relative histories require a reference frame mean")
            if self.reference_frame_start_s is None or self.reference_frame_end_s is None:
                raise ValueError("Frame-relative histories require reference frame bounds")

    @property
    def n_observations(self) -> int:
        return int(np.count_nonzero(np.all(self.mask, axis=1)))

    def subset(self, indices: np.ndarray) -> "XYHistory":
        idx = np.asarray(indices, dtype=int)
        frame_start = None if self.frame_start_s is None else self.frame_start_s[idx]
        frame_end = None if self.frame_end_s is None else self.frame_end_s[idx]
        return XYHistory(
            time_s=self.time_s[idx],
            availability_time_s=self.availability_time_s[idx],
            values_nm=self.values_nm[idx],
            sigma_nm=self.sigma_nm[idx],
            mask=self.mask[idx],
            axes=self.axes,
            cadence=self.cadence,
            mode=self.mode,
            reference_time_s=self.reference_time_s,
            reference_is_frame_mean=self.reference_is_frame_mean,
            frame_start_s=frame_start,
            frame_end_s=frame_end,
            reference_frame_start_s=self.reference_frame_start_s,
            reference_frame_end_s=self.reference_frame_end_s,
            reference_policy=self.reference_policy,
            metadata=dict(self.metadata),
        )


@dataclass
class TemperatureHistory:
    """Temperature measurements available by the decision time."""

    observation: TemperatureObservation
    availability_time_s: np.ndarray
    release_policy: str = "sample timestamp plus declared processing latency"

    def __post_init__(self) -> None:
        self.availability_time_s = np.asarray(self.availability_time_s, dtype=float)
        if self.availability_time_s.shape != self.observation.time_s.shape:
            raise ValueError("Temperature availability must align with observations")

    @property
    def n_observations(self) -> int:
        return int(np.count_nonzero(self.observation.mask))


@dataclass
class Phase3LatentRun:
    """One latent synthetic run plus evaluation-only truth.

    ``truth`` is attached for scoring and plotting only.  Forecast inputs are
    constructed from histories and the declared program schedule, never from
    this object directly.
    """

    run_id: str
    group_id: str
    scenario: str
    member: str
    protocol_name: str
    strength_1_per_K: float
    instrument_id: str
    truth: GroundTruthRun
    noise_scale: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Latent truth generation
# ---------------------------------------------------------------------------
def simulate_nominal_truth(
    program: Any,
    thermal: ThermalConfig,
    coupling: np.ndarray,
    *,
    instrument_id: str,
) -> GroundTruthRun:
    """Correctly specified six-state matched control (no model mismatch)."""

    return simulate_ground_truth(
        program,
        thermal,
        coupling,
        mismatch=None,
        instrument_id=instrument_id,
    )


def simulate_temperature_coupling_truth(
    program: Any,
    thermal: ThermalConfig,
    coupling: np.ndarray,
    *,
    strength_1_per_K: float,
    instrument_id: str,
) -> GroundTruthRun:
    """Use the actual Phase 2 generator for temperature-dependent coupling."""

    mismatch = ModelMismatchConfig(
        mechanism="temperature_dependent_coupling",
        temperature_coupling_fraction_per_K=float(strength_1_per_K),
    )
    return simulate_ground_truth(
        program,
        thermal,
        coupling,
        mismatch=mismatch,
        instrument_id=instrument_id,
    )


def paired_frame_perturbation(
    truth: GroundTruthRun,
    *,
    t0_s: float,
    L_s: float,
    a_K: float,
    sign: float,
) -> GroundTruthRun:
    """Add a one-sided hidden-frame perturbation to a constant-coupling run.

    The perturbation is zero before ``t0 - L`` and is initialized so that its
    value at ``t0`` is exactly ``sign * a_K``.  It is propagated with the
    frame's linear decay only; holder, scanner, stage, sensors, and all other
    instrument parameters are unchanged.
    """

    if sign not in (-1.0, 1.0):
        raise ValueError("sign must be +1 or -1")
    times = np.asarray(truth.time_s, dtype=float)
    onset = float(t0_s - L_s)
    tau = float(truth.thermal_config.tau_frame_s)
    delta = np.zeros_like(times)
    active = times >= onset - 1.0e-12
    delta[active] = float(sign) * float(a_K) * np.exp((float(t0_s) - times[active]) / tau)
    delta_rate = -delta / tau

    theta = truth.theta.copy()
    if theta.shape[1] != 5:
        raise ValueError("Paired hidden-frame control requires the five-feature model")
    theta[:, 3] = theta[:, 3] + delta
    coupling = truth.coupling_matrix.copy()
    if coupling.shape != (3, 5):
        raise ValueError("Paired hidden-frame control requires a 3x5 coupling matrix")
    drift = truth.drift_nm + coupling[:, 3][None, :] * delta[:, None]
    velocity = truth.velocity_nm_s + coupling[:, 3][None, :] * delta_rate[:, None]
    hidden = (
        None
        if truth.hidden_states_C is None
        else truth.hidden_states_C.copy()
    )
    if hidden is not None:
        hidden[:, 4] = hidden[:, 4] + delta
    metadata = dict(truth.metadata)
    metadata.update(
        {
            "paired_frame_sign": float(sign),
            "paired_frame_a_K": float(a_K),
            "paired_frame_L_s": float(L_s),
            "paired_frame_onset_s": onset,
        }
    )
    return GroundTruthRun(
        time_s=truth.time_s.copy(),
        stage_temperature_C=truth.stage_temperature_C.copy(),
        sensor_true_C=truth.sensor_true_C.copy(),
        drift_nm=drift,
        velocity_nm_s=velocity,
        theta=theta,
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


def theoretical_paired_x_separation(
    horizon_s: float,
    B_x_frame_nm_per_K: float,
    a_K: float,
    tau_frame_s: float,
) -> float:
    """Absolute X-increment separation for the paired control at a horizon."""

    if horizon_s < 0.0 or tau_frame_s <= 0.0:
        raise ValueError("horizon_s must be >= 0 and tau_frame_s must be positive")
    return 2.0 * abs(float(B_x_frame_nm_per_K)) * float(a_K) * (
        1.0 - np.exp(-float(horizon_s) / float(tau_frame_s))
    )


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------
def dense_xy_history(
    truth: GroundTruthRun,
    *,
    end_time_s: float,
    latency_s: float,
    sigma_nm: Sequence[float],
    random_seed: int,
    noise_scale: float = 1.0,
    sampling_interval_s: float = 1.0,
) -> XYHistory:
    """Causal dense relative-XY measurements from the run's start.

    The diagnostic cadence is one relative measurement per 1 s.  This is
    explicitly a synthetic diagnostic and is not an HS-AFM acquisition cadence.
    Each value is ``d(t) - d(0)`` with a declared reference at t=0.  Using
    cumulative relative displacement retains the low-frequency drift signal;
    differencing adjacent 1 s samples would bury the signal below the 0.75 nm
    per-sample registration noise.
    """

    if sampling_interval_s <= 0.0:
        raise ValueError("sampling_interval_s must be positive")
    t_max = float(end_time_s) - float(latency_s)
    n = int(np.floor(t_max / sampling_interval_s + 1.0e-12))
    if n < 1:
        return _empty_xy_history(cadence="dense_1s", mode="instantaneous_relative")
    times = np.arange(1, n + 1, dtype=float) * float(sampling_interval_s)
    truth_times = np.asarray(truth.time_s, dtype=float)
    # The synthetic protocol grid is 1 s; interpolate only if a caller supplies
    # a different sampling interval.
    if sampling_interval_s == 1.0 and np.allclose(
        truth_times[: n + 1], np.arange(n + 1, dtype=float), rtol=0.0, atol=1.0e-9
    ):
        current_drift = truth.drift_nm[1 : n + 1, :2]
        reference_drift = truth.drift_nm[0, :2]
    else:
        from .drift_model import drift_at_times

        trajectory = truth.drift_trajectory()
        current_drift = drift_at_times(trajectory, times)[:, :2]
        reference_drift = drift_at_times(
            trajectory, np.asarray([0.0], dtype=float)
        )[0, :2]
    true_relative = current_drift - reference_drift[None, :]

    rng = np.random.default_rng(int(random_seed))
    noise = rng.normal(
        0.0,
        np.asarray(sigma_nm, dtype=float)[None, :] * float(noise_scale),
        size=true_relative.shape,
    )
    values = true_relative + noise
    mask = np.ones_like(values, dtype=bool)
    return XYHistory(
        time_s=times,
        availability_time_s=times + float(latency_s),
        values_nm=values,
        sigma_nm=np.tile(
            np.asarray(sigma_nm, dtype=float) * float(noise_scale), (n, 1)
        ),
        mask=mask,
        axes=AXIS_XY,
        cadence="dense_1s",
        mode="instantaneous_relative",
        reference_time_s=0.0,
        reference_is_frame_mean=False,
        reference_policy=(
            "relative to the known synthetic start at t=0; the reference sample "
            "is not a noisy measurement and the first observation is at t=1 s"
        ),
        metadata={
            "synthetic_cadence": "1 s diagnostic relative measurements",
            "hs_afm_actual_cadence": False,
            "latency_s": float(latency_s),
            "random_seed": int(random_seed),
        },
    )


def _empty_xy_history(*, cadence: str, mode: str) -> XYHistory:
    empty2 = np.zeros((0, 2), dtype=float)
    empty1 = np.zeros((0,), dtype=float)
    frame_mode = mode == "frame_relative"
    return XYHistory(
        time_s=empty1,
        availability_time_s=empty1,
        values_nm=empty2,
        sigma_nm=empty2,
        mask=np.zeros((0, 2), dtype=bool),
        axes=AXIS_XY,
        cadence=cadence,
        mode=mode,
        reference_time_s=0.0,
        reference_is_frame_mean=bool(frame_mode),
        frame_start_s=empty1 if frame_mode else None,
        frame_end_s=empty1 if frame_mode else None,
        reference_frame_start_s=0.0 if frame_mode else None,
        reference_frame_end_s=0.0 if frame_mode else None,
        reference_policy="no completed history",
    )


def sparse_frame_xy_history(
    truth: GroundTruthRun,
    *,
    end_time_s: float,
    frame_time_s: float,
    latency_s: float,
    sigma_nm: Sequence[float],
    random_seed: int,
    noise_scale: float = 1.0,
    start_time_s: float = 0.0,
) -> XYHistory:
    """Causal frame-level relative-XY measurements with release latency.

    Frames are complete intervals of ``frame_time_s``.  Each usable frame
    supplies its mean displacement relative to the mean of frame 0.  It is
    released at the current frame end plus the declared processing latency,
    not at the frame midpoint.  This deliberately makes the 240 s frame cadence
    distinct from the dense diagnostic.
    """

    frame_time = float(frame_time_s)
    if frame_time <= 0.0:
        raise ValueError("frame_time_s must be positive")
    # Frames 0..n_frames-1 are complete and released.  Frame 0 is the reference
    # frame; only frames k >= 1 are observations.
    n_frames = int(
        np.floor(
            (float(end_time_s) - float(start_time_s) - latency_s) / frame_time
            + 1.0e-12
        )
    )
    if n_frames < 2:
        return _empty_xy_history(cadence="sparse_delayed_frames", mode="frame_relative")
    frame_starts = start_time_s + frame_time * np.arange(n_frames, dtype=float)
    frame_ends = frame_starts + frame_time
    averages = frame_average_timeseries(
        np.asarray(truth.time_s, dtype=float),
        np.asarray(truth.drift_nm[:, :2], dtype=float),
        frame_starts,
        frame_ends,
    )
    current_k = np.arange(1, n_frames, dtype=int)
    true_relative = averages[current_k] - averages[0][None, :]
    rng = np.random.default_rng(int(random_seed))
    noise = rng.normal(
        0.0,
        np.asarray(sigma_nm, dtype=float)[None, :] * float(noise_scale),
        size=true_relative.shape,
    )
    values = true_relative + noise
    current_starts = frame_starts[current_k]
    current_ends = frame_ends[current_k]
    centers = 0.5 * (current_starts + current_ends)
    reference_start = float(frame_starts[0])
    reference_end = float(frame_ends[0])
    return XYHistory(
        time_s=centers,
        availability_time_s=current_ends + float(latency_s),
        values_nm=values,
        sigma_nm=np.tile(
            np.asarray(sigma_nm, dtype=float) * float(noise_scale),
            (current_k.size, 1),
        ),
        mask=np.ones_like(values, dtype=bool),
        axes=AXIS_XY,
        cadence="sparse_delayed_frames",
        mode="frame_relative",
        reference_time_s=0.5 * (reference_start + reference_end),
        reference_is_frame_mean=True,
        frame_start_s=current_starts,
        frame_end_s=current_ends,
        reference_frame_start_s=reference_start,
        reference_frame_end_s=reference_end,
        reference_policy=(
            "mean over the current frame minus the mean over reference frame 0; "
            "current frame is released at frame end plus processing latency"
        ),
        metadata={
            "synthetic_cadence": f"{frame_time:g} s frame-level relative measurements",
            "hs_afm_actual_cadence": False,
            "frame_time_s": frame_time,
            "latency_s": float(latency_s),
            "random_seed": int(random_seed),
            "reference_frame_start_s": reference_start,
            "reference_frame_end_s": reference_end,
        },
    )


def filter_xy_history(
    history: XYHistory,
    *,
    decision_time_s: float,
    window_s: float | None = None,
) -> XYHistory:
    """Keep only released increments, optionally in a recent causal window."""

    keep = history.availability_time_s <= float(decision_time_s) + 1.0e-12
    if window_s is not None:
        keep &= history.time_s >= float(decision_time_s) - float(window_s) - 1.0e-12
    return history.subset(np.flatnonzero(keep))


def temperature_history(
    truth: GroundTruthRun,
    *,
    decision_time_s: float,
    latency_s: float,
    sigma_C: float,
    random_seed: int,
    noise_scale: float = 1.0,
    sensor_indices: Sequence[int] = (0, 1, 2, 3),
    bias_C: Sequence[float] | None = None,
) -> TemperatureHistory:
    """Holder-temperature measurements released by the decision time."""

    cutoff = float(decision_time_s) - float(latency_s)
    all_times = np.asarray(truth.time_s, dtype=float)
    keep = all_times <= cutoff + 1.0e-12
    times = all_times[keep]
    sensors = tuple(int(i) for i in sensor_indices)
    bias = (
        np.zeros(len(sensors), dtype=float)
        if bias_C is None
        else np.asarray(bias_C, dtype=float)
    )
    if bias.shape != (len(sensors),):
        raise ValueError("bias_C must match sensor_indices")
    truth_values = np.asarray(truth.sensor_true_C[:, sensors], dtype=float)[keep]
    rng = np.random.default_rng(int(random_seed))
    noise = rng.normal(
        0.0,
        float(sigma_C) * float(noise_scale),
        size=truth_values.shape,
    )
    values = truth_values + bias[None, :] + noise
    sigma = np.full_like(values, float(sigma_C) * float(noise_scale))
    observation = TemperatureObservation(
        time_s=times.copy(),
        sensor_indices=sensors,
        values_C=values,
        sigma_C=sigma,
        mask=np.ones_like(values, dtype=bool),
        bias_C=bias,
    )
    return TemperatureHistory(
        observation=observation,
        availability_time_s=times + float(latency_s),
    )


def filter_temperature_history(
    observation: TemperatureObservation,
    *,
    decision_time_s: float,
    latency_s: float,
) -> TemperatureObservation:
    """Slice an observation object to measurements released by the decision."""

    keep = np.asarray(observation.time_s, dtype=float) <= float(decision_time_s) - float(latency_s) + 1.0e-12
    return TemperatureObservation(
        time_s=np.asarray(observation.time_s, dtype=float)[keep].copy(),
        sensor_indices=tuple(observation.sensor_indices),
        values_C=np.asarray(observation.values_C, dtype=float)[keep].copy(),
        sigma_C=np.asarray(observation.sigma_C, dtype=float)[keep].copy(),
        mask=np.asarray(observation.mask, dtype=bool)[keep].copy(),
        bias_C=np.asarray(observation.bias_C, dtype=float).copy(),
    )


# ---------------------------------------------------------------------------
# Protocol and split helpers
# ---------------------------------------------------------------------------
def load_phase3_protocols(project_root: str | Path) -> dict[str, Any]:
    protocols, _ = load_phase2_protocols_yaml(
        Path(project_root) / "configs" / "phase2_protocols.yaml"
    )
    # The YAML loader returns the preserved Phase 2 programs.  Constructing the
    # canonical P1--P6 objects as a check also catches a malformed YAML.
    canonical = build_benchmark_protocols()
    if set(protocols) != set(canonical):
        raise ValueError("Phase 2 protocol definitions changed in an unexpected way")
    return protocols


def phase3_scan_config(project_root: str | Path, t0_s: float, frame_time_s: float) -> ScanConfig:
    base = load_scan_config(Path(project_root) / "configs" / "scan.yaml")
    return replace(
        base,
        frame_time_s=float(frame_time_s),
        start_at="absolute",
        start_offset_s=float(t0_s),
        drift_reference="scan_start",
    )


def protocol_cycle(names: Sequence[str], index: int) -> str:
    if not names:
        raise ValueError("protocol cycle must be non-empty")
    return str(names[int(index) % len(names)])


def calibration_run_specs(
    config: Any,
    *,
    strength_1_per_K: float,
) -> list[dict[str, Any]]:
    """Deterministic calibration run specifications for one strength."""

    specs: list[dict[str, Any]] = []
    for protocol in config.calibration_protocols:
        for replicate in range(int(config.n_calibration_replicates)):
            specs.append(
                {
                    "protocol_name": str(protocol),
                    "replicate": int(replicate),
                    "strength_1_per_K": float(strength_1_per_K),
                    "run_id": f"cal|{strength_1_per_K:g}|{protocol}|r{replicate}",
                    "seed": stable_seed(
                        config.random_seed,
                        "calibration",
                        "measurement",
                        strength_1_per_K,
                        protocol,
                        replicate,
                    ),
                }
            )
    return specs


def sealed_design_manifest(project_root: str | Path) -> dict[str, Any]:
    """Hash and describe the sealed final-confirmation design without running it."""

    from .phase3_config import file_sha256, load_sealed_protocol_payload

    root = Path(project_root).resolve()
    path = root / "configs" / "phase3_sealed_protocols.yaml"
    payload = load_sealed_protocol_payload(path)
    return {
        "file": str(path.relative_to(root)),
        "sha256": file_sha256(path),
        "sealed_for": payload["sealed_for"],
        "protocols": sorted(payload["protocols"]),
        "admissible_ranges": payload.get("admissible_ranges", {}),
        "executed_in_phase3a": False,
        "note": (
            "The sealed programs are defined and hashed before Stage 3A fitting. "
            "Stage 3A does not generate their truth, observations, or scores."
        ),
    }
