"""Configuration and path resolution for the integrated demonstration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from .utils import read_yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "bridge.yaml"

_PATH_KEYS = (
    "presentation_root",
    "simuscan_drift_root",
    "simuscan_root",
    "existing_severity_dataset",
    "existing_drift_weights",
    "existing_severity_eval",
    "outputs_root",
)


@dataclass(frozen=True)
class BridgeConfig:
    project_root: Path
    config_path: Path
    raw: Mapping[str, Any]
    paths: Mapping[str, Path]

    @property
    def presentation_root(self) -> Path:
        return self.paths["presentation_root"]

    @property
    def simuscan_drift_root(self) -> Path:
        return self.paths["simuscan_drift_root"]

    @property
    def simuscan_root(self) -> Path:
        return self.paths["simuscan_root"]

    @property
    def existing_severity_dataset(self) -> Path:
        return self.paths["existing_severity_dataset"]

    @property
    def existing_drift_weights(self) -> Path:
        return self.paths["existing_drift_weights"]

    @property
    def existing_severity_eval(self) -> Path:
        return self.paths["existing_severity_eval"]

    @property
    def outputs_root(self) -> Path:
        return self.paths["outputs_root"]

    @property
    def program_a_path(self) -> Path:
        return self.presentation_root / self.raw["presentation"]["program_a"]

    @property
    def program_b_path(self) -> Path:
        return self.presentation_root / self.raw["presentation"]["program_b"]

    @property
    def instrument_path(self) -> Path:
        return self.presentation_root / self.raw["presentation"]["instrument"]

    @property
    def scan_path(self) -> Path:
        return self.presentation_root / self.raw["presentation"]["scan"]

    @property
    def original_metrics_path(self) -> Path:
        return self.presentation_root / self.raw["presentation"]["original_metrics"]

    @property
    def original_notebook_path(self) -> Path:
        return self.presentation_root / self.raw["presentation"]["original_notebook"]

    @property
    def base_weights_path(self) -> Path:
        return self.simuscan_root / self.raw["assets"]["base_weights"]

    @property
    def source_dataset_dir(self) -> Path:
        return self.simuscan_root / self.raw["assets"]["dataset_dir"]

    @property
    def source_names(self):
        return list(self.raw["dataset"]["source_names"])

    @property
    def target_names(self):
        return list(self.raw["dataset"]["target_names"])

    @property
    def class_map(self) -> Dict[int, int]:
        return {int(key): int(value) for key, value in self.raw["dataset"]["class_map"].items()}

    @property
    def expected_split_counts(self) -> Dict[str, int]:
        return dict(self.raw["dataset"]["expected_split_counts"])

    @property
    def expected_test_objects(self) -> int:
        return int(self.raw["dataset"]["expected_test_objects"])

    @property
    def inference(self) -> Mapping[str, Any]:
        return self.raw["inference"]

    @property
    def training(self) -> Mapping[str, Any]:
        return self.raw["training"]

    @property
    def replay(self) -> Mapping[str, Any]:
        return self.raw["replay"]

    @property
    def physics(self) -> Mapping[str, Any]:
        return self.raw["physics"]

    def run_dir(self, run_id: str) -> Path:
        if not run_id:
            raise ValueError("run_id must be non-empty")
        return self.outputs_root / run_id

    def relative_to_project(self, path: Path) -> str:
        from .utils import relative_path

        return relative_path(path, self.project_root)


def _resolve_path(project_root: Path, value: Union[str, Path]) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def load_bridge_config(
    path: Optional[Union[str, Path]] = None,
    *,
    project_root: Optional[Union[str, Path]] = None,
    presentation_root: Optional[Union[str, Path]] = None,
    simuscan_root: Optional[Union[str, Path]] = None,
    simuscan_drift_root: Optional[Union[str, Path]] = None,
    outputs_root: Optional[Union[str, Path]] = None,
) -> BridgeConfig:
    root = Path(project_root).resolve() if project_root else PROJECT_ROOT
    config_path = Path(path).resolve() if path else (root / "configs" / "bridge.yaml")
    raw = read_yaml(config_path)
    raw_paths = dict(raw.get("paths", {}))
    if presentation_root is not None:
        raw_paths["presentation_root"] = str(presentation_root)
    if simuscan_root is not None:
        raw_paths["simuscan_root"] = str(simuscan_root)
    if simuscan_drift_root is not None:
        raw_paths["simuscan_drift_root"] = str(simuscan_drift_root)
    if outputs_root is not None:
        raw_paths["outputs_root"] = str(outputs_root)
    resolved = {key: _resolve_path(root, raw_paths[key]) for key in _PATH_KEYS if key in raw_paths}
    missing = [key for key in _PATH_KEYS if key not in resolved]
    if missing:
        raise ValueError(f"Config is missing path keys: {missing}")
    raw["paths"] = {key: str(value) for key, value in raw_paths.items()}
    return BridgeConfig(
        project_root=root,
        config_path=config_path,
        raw=raw,
        paths=resolved,
    )
