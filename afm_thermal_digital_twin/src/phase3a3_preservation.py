"""Preservation hashing for Phase 3A.3.

Only explicitly allow-listed, non-sealed historical artifacts are hashed.  The
sealed confirmation protocol file is never opened, hashed, copied, imported, or
listed by this module.  New Phase 3A.3 artifacts are written only under
``results/phase3a3`` and the new Phase 3A.3 source/config/test paths.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_HISTORICAL_DIRECTORIES = (
    "results/phase2",
    "results/phase3",
    "results/phase3a2",
    "results/comparison",
    "results/figures",
    "results/sensitivity",
    "results/verification",
    "results/fast_heating",
    "results/slow_heating",
    "notebooks",
    "tests",
    "src",
)
_HISTORICAL_CONFIG_FILES = (
    "configs/instrument.yaml",
    "configs/scan.yaml",
    "configs/fast_heating.yaml",
    "configs/slow_heating.yaml",
    "configs/phase2_calibration.yaml",
    "configs/phase2_protocols.yaml",
    "configs/phase3.yaml",
    "configs/phase3a1.yaml",
    "configs/phase3a2.yaml",
)
_HISTORICAL_ROOT_FILES = (
    "PHASE2_IDENTIFIABILITY_REPORT.md",
    "PHASE2_SCIENTIFIC_SUMMARY.md",
    "PHASE3A1_DECISION.md",
    "PHASE3A2_DECISION.md",
    "PHASE3A2_SCIENTIFIC_SUMMARY.md",
    "PHASE3A_DECISION_REPORT.md",
    "PHASE3_SCIENTIFIC_SUMMARY.md",
    "SCIENTIFIC_SUMMARY.md",
    "README.md",
    "requirements.txt",
    "pytest.ini",
    "main.py",
    "main_phase2.py",
    "main_phase3.py",
    "main_phase3a2.py",
    "create_phase3a2_notebook.py",
    "execute_phase2_notebooks.py",
    "execute_phase3_notebook.py",
    "execute_phase3a2_notebook.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _allowed_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for relative in _HISTORICAL_DIRECTORIES:
        directory = root / relative
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            if any(part in {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"} for part in path.parts):
                continue
            if path.suffix in {".pyc", ".pyo"}:
                continue
            files.append(path)
    for relative in _HISTORICAL_CONFIG_FILES + _HISTORICAL_ROOT_FILES:
        path = root / relative
        if path.is_file():
            files.append(path)
    return sorted(set(files))


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def build_manifest(root: str | Path, output_path: str | Path) -> dict[str, Any]:
    root_path = Path(root).resolve()
    files = _allowed_files(root_path)
    entries: list[dict[str, Any]] = []
    for path in files:
        entries.append(
            {
                "path": _relative(root_path, path),
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
            }
        )
    payload = {
        "phase": "3A.3",
        "kind": "historical_preservation_before",
        "n_files": len(entries),
        "scope": (
            "Explicit allow-list of non-sealed Phase 1-3A.2 source, tests, "
            "configs, notebooks, reports, and result trees. The sealed "
            "confirmation protocol file is excluded and was not accessed."
        ),
        "files": entries,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "n_files": len(entries),
        "manifest": str(output),
        "total_bytes": int(sum(entry["size_bytes"] for entry in entries)),
    }


def verify_manifest(
    root: str | Path,
    before_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    root_path = Path(root).resolve()
    before = json.loads(Path(before_path).read_text(encoding="utf-8"))
    current_files = {_relative(root_path, path): path for path in _allowed_files(root_path)}
    missing: list[str] = []
    changed: list[str] = []
    for entry in before["files"]:
        relative = str(entry["path"])
        path = root_path / relative
        if not path.is_file():
            missing.append(relative)
            continue
        if _sha256(path) != str(entry["sha256"]):
            changed.append(relative)
    before_paths = {str(entry["path"]) for entry in before["files"]}
    new_files = sorted(set(current_files) - before_paths)
    payload = {
        "phase": "3A.3",
        "kind": "historical_preservation_after",
        "n_historical_files": len(before["files"]),
        "n_missing": len(missing),
        "n_changed": len(changed),
        "historical_unchanged": bool(not missing and not changed),
        "missing": missing,
        "changed": changed,
        "n_new_files_in_allowlisted_paths": len(new_files),
        "new_files": new_files,
        "scope": (
            "Only the before-manifest historical files are compared. New "
            "Phase 3A.3 source/config/test/notebook/result files are expected "
            "and are reported separately. The sealed protocol file is excluded."
        ),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
