"""Thermal-drift trajectory bank, sampling, and generation from the twin."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class ProtocolTrajectory:
    name: str
    t_s: np.ndarray
    dx_nm: np.ndarray
    dy_nm: np.ndarray
    hold_start_s: float
    hold_end_s: float


@dataclass
class DriftBank:
    protocols: Dict[str, ProtocolTrajectory]

    @property
    def names(self) -> List[str]:
        return list(self.protocols.keys())

    def sample_row_drift(
        self,
        rng: np.random.Generator,
        frame_time_s: float,
        height: int,
    ) -> Tuple[np.ndarray, np.ndarray, str, float]:
        if not self.protocols:
            raise ValueError("Drift bank contains no protocols")
        if height < 2:
            raise ValueError("height must be at least 2")
        if frame_time_s <= 0:
            raise ValueError("frame_time_s must be positive")
        names = list(self.protocols.keys())
        name = names[int(rng.integers(0, len(names)))]
        protocol = self.protocols[name]
        hold_duration = protocol.hold_end_s - protocol.hold_start_s
        if frame_time_s > hold_duration + 1e-9:
            raise ValueError(
                f"frame_time_s ({frame_time_s}) is longer than the hold duration "
                f"of protocol {name!r} ({hold_duration})"
            )
        latest_start = protocol.hold_end_s - frame_time_s
        if latest_start <= protocol.hold_start_s:
            start = protocol.hold_start_s
        else:
            start = float(rng.uniform(protocol.hold_start_s, latest_start))
        times = np.linspace(start, start + frame_time_s, height)
        dx = np.interp(times, protocol.t_s, protocol.dx_nm)
        dy = np.interp(times, protocol.t_s, protocol.dy_nm)
        dx = dx - dx[0]
        dy = dy - dy[0]
        return dx, dy, name, float(start)


def _validate_protocol(protocol: ProtocolTrajectory) -> None:
    if not protocol.name:
        raise ValueError("Protocol name must be non-empty")
    count = protocol.t_s.shape[0]
    if count < 2:
        raise ValueError(f"Protocol {protocol.name!r} must have at least 2 time points")
    for label, array in (
        ("t_s", protocol.t_s),
        ("dx_nm", protocol.dx_nm),
        ("dy_nm", protocol.dy_nm),
    ):
        if array.ndim != 1 or array.shape[0] != count:
            raise ValueError(
                f"{protocol.name}.{label} must be a 1-D array of length {count}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{protocol.name}.{label} contains non-finite values")
    if np.any(np.diff(protocol.t_s) <= 0):
        raise ValueError(f"{protocol.name}.t_s must be strictly increasing")
    if protocol.hold_end_s <= protocol.hold_start_s:
        raise ValueError(f"{protocol.name} hold interval is empty")


def bank_from_protocols(protocols: Sequence[ProtocolTrajectory]) -> DriftBank:
    result = {}
    for protocol in protocols:
        _validate_protocol(protocol)
        if protocol.name in result:
            raise ValueError(f"Duplicate protocol name: {protocol.name!r}")
        result[protocol.name] = protocol
    if not result:
        raise ValueError("At least one protocol is required")
    return DriftBank(result)


def save_bank(bank: DriftBank, path: Path) -> None:
    if not bank.protocols:
        raise ValueError("Cannot save an empty drift bank")
    arrays = {}
    for name, protocol in bank.protocols.items():
        _validate_protocol(protocol)
        arrays[f"{name}__t_s"] = np.asarray(protocol.t_s, dtype=float)
        arrays[f"{name}__dx_nm"] = np.asarray(protocol.dx_nm, dtype=float)
        arrays[f"{name}__dy_nm"] = np.asarray(protocol.dy_nm, dtype=float)
        arrays[f"{name}__hold_start_s"] = np.asarray(protocol.hold_start_s, dtype=float)
        arrays[f"{name}__hold_end_s"] = np.asarray(protocol.hold_end_s, dtype=float)
    arrays["protocol_names"] = np.asarray(bank.names, dtype=str)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_bank(path: Path) -> DriftBank:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Drift bank not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "protocol_names" not in data:
            raise ValueError(f"{path} is not a valid drift bank (missing protocol_names)")
        names = [str(name) for name in np.atleast_1d(data["protocol_names"]).tolist()]
        protocols = {}
        for name in names:
            required = [
                f"{name}__t_s",
                f"{name}__dx_nm",
                f"{name}__dy_nm",
                f"{name}__hold_start_s",
                f"{name}__hold_end_s",
            ]
            missing = [key for key in required if key not in data]
            if missing:
                raise ValueError(f"Drift bank {path} is missing keys for {name!r}: {missing}")
            protocol = ProtocolTrajectory(
                name=name,
                t_s=np.asarray(data[f"{name}__t_s"], dtype=float),
                dx_nm=np.asarray(data[f"{name}__dx_nm"], dtype=float),
                dy_nm=np.asarray(data[f"{name}__dy_nm"], dtype=float),
                hold_start_s=float(data[f"{name}__hold_start_s"]),
                hold_end_s=float(data[f"{name}__hold_end_s"]),
            )
            _validate_protocol(protocol)
            protocols[name] = protocol
    if not protocols:
        raise ValueError(f"Drift bank {path} contains no protocols")
    return DriftBank(protocols)


def build_bank_from_twin(
    twin_root: Path,
    output_path: Path,
    protocol_names: Sequence[str] = ("fast_heating", "slow_heating"),
) -> DriftBank:
    twin_root = Path(twin_root).resolve()
    config_dir = twin_root / "configs"
    if not config_dir.is_dir():
        raise FileNotFoundError(
            f"afm_thermal_digital_twin config directory not found: {config_dir}"
        )
    sys.path.insert(0, str(twin_root))
    try:
        from src.configuration import load_instrument_configs, load_temperature_program
        from src.drift_model import compute_drift
        from src.thermal_model import simulate_thermal
    except Exception as exc:
        raise RuntimeError(
            f"Could not import the thermal digital twin from {twin_root}: {exc}"
        ) from exc

    instrument = load_instrument_configs(config_dir / "instrument.yaml")
    trajectories = []
    for name in protocol_names:
        program_path = config_dir / f"{name}.yaml"
        if not program_path.is_file():
            raise FileNotFoundError(f"Protocol config not found: {program_path}")
        program = load_temperature_program(program_path)
        thermal = simulate_thermal(
            program,
            instrument.thermal,
            output_times_s=program.time_grid(),
        )
        drift = compute_drift(thermal, instrument.thermo_mechanical)
        hold_start = float(program.phase_start_time("holding"))
        hold_end = hold_start + float(program.holding_duration_s)
        mask = (drift.time_s >= hold_start - 1e-9) & (drift.time_s <= hold_end + 1e-9)
        if int(mask.sum()) < 2:
            raise ValueError(f"Protocol {name!r} does not contain a usable hold interval")
        trajectories.append(
            ProtocolTrajectory(
                name=name,
                t_s=np.asarray(drift.time_s[mask], dtype=float),
                dx_nm=np.asarray(drift.x_nm[mask], dtype=float),
                dy_nm=np.asarray(drift.y_nm[mask], dtype=float),
                hold_start_s=hold_start,
                hold_end_s=hold_end,
            )
        )
    bank = bank_from_protocols(trajectories)
    save_bank(bank, output_path)
    return bank
