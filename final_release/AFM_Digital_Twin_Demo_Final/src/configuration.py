"""Typed configuration loading and reproducible YAML snapshots.

The YAML files are separated by physical role:

``configs/instrument.yaml`` contains four explicitly named sections:
``thermal``, ``thermo_mechanical``, ``sensors``, and ``reference_surface``.
The temperature protocol and raster-scan settings live in their own files.
Nothing in the protocol files changes the instrument parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .drift_model import DriftModelConfig
from .raster_scan import ScanConfig
from .reference_surface import ReferenceSurfaceConfig
from .temperature_program import TemperatureProgramConfig
from .thermal_model import ThermalConfig
from .virtual_sensors import SensorConfig


@dataclass(frozen=True)
class InstrumentConfigs:
    """Typed bundle of all instrument, sensor, coupling, and surface settings."""

    thermal: ThermalConfig
    thermo_mechanical: DriftModelConfig
    sensors: SensorConfig
    reference_surface: ReferenceSurfaceConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "thermal": self.thermal.to_dict(),
            "thermo_mechanical": self.thermo_mechanical.to_dict(),
            "sensors": self.sensors.to_dict(),
            "reference_surface": self.reference_surface.to_dict(),
        }


@dataclass(frozen=True)
class SimulationConfig:
    """Complete configuration for one protocol run."""

    instrument: InstrumentConfigs
    temperature_program: TemperatureProgramConfig
    scan: ScanConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument.to_dict(),
            "temperature_program": self.temperature_program.to_dict(),
            "scan": self.scan.to_dict(),
        }


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        raise ValueError(f"YAML file is empty: {path}")
    if not isinstance(data, Mapping):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return dict(data)


def load_instrument_configs(path: str | Path) -> InstrumentConfigs:
    """Load and validate the four named sections of ``instrument.yaml``."""
    data = _read_yaml(path)
    required = {"thermal", "thermo_mechanical", "sensors", "reference_surface"}
    missing = required - set(data)
    unknown = set(data) - required
    if missing:
        raise ValueError(f"Missing instrument sections: {sorted(missing)}")
    if unknown:
        raise ValueError(f"Unknown instrument sections: {sorted(unknown)}")
    return InstrumentConfigs(
        thermal=ThermalConfig.from_dict(data["thermal"]),
        thermo_mechanical=DriftModelConfig.from_dict(data["thermo_mechanical"]),
        sensors=SensorConfig.from_dict(data["sensors"]),
        reference_surface=ReferenceSurfaceConfig.from_dict(data["reference_surface"]),
    )


def load_temperature_program(path: str | Path) -> TemperatureProgramConfig:
    """Load and validate a temperature-program YAML file."""
    return TemperatureProgramConfig.from_dict(_read_yaml(path))


def load_scan_config(path: str | Path) -> ScanConfig:
    """Load and validate a raster-scan YAML file."""
    return ScanConfig.from_dict(_read_yaml(path))


def load_simulation_config(
    instrument_path: str | Path,
    protocol_path: str | Path,
    scan_path: str | Path,
) -> SimulationConfig:
    """Load one complete protocol configuration from the three YAML files."""
    return SimulationConfig(
        instrument=load_instrument_configs(instrument_path),
        temperature_program=load_temperature_program(protocol_path),
        scan=load_scan_config(scan_path),
    )


def _to_plain(value: Any) -> Any:
    """Convert dataclasses, tuples, paths, and NumPy scalars to YAML-safe values."""
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except (AttributeError, ValueError):
            pass
    if hasattr(value, "__dataclass_fields__"):
        return _to_plain(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_yaml(data: Mapping[str, Any], path: str | Path) -> None:
    """Write a configuration snapshot with stable key order and UTF-8 text."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(
            _to_plain(data),
            handle,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )


def write_config_snapshot(config: SimulationConfig, path: str | Path) -> None:
    """Write a reproducible snapshot containing all protocol and instrument settings."""
    write_yaml(config.to_dict(), path)
