"""Phase 3A.3 synthetic instruments, groups, and new evaluation protocols.

The new evaluation protocols E1-E6 are non-sealed program implementations in
``configs/phase3a3_protocols.yaml``.  The underlying synthetic generator is the
preserved Phase 3A.2 generator.  Only seeds, program implementations, and the
new group prefix differ.  Ground-truth strengths remain evaluation-only.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from .phase3a2_simulation import (
    Phase3A2Instrument,
    Phase3A2PriorSpec,
    Phase3A2RunSpec,
    build_phase3a2_groups,
    build_phase3a2_instruments,
    build_phase3a2_prior_specs,
    phase3a2_group_assignments,
)
from .phase3a3_config import Phase3A3Config, load_phase3a3_protocols


def build_phase3a3_protocol_map(service: Any, config: Phase3A3Config) -> dict[str, Any]:
    """Merge preserved protocols with the new non-sealed E programs."""

    programs = dict(service.protocols)
    programs.update(load_phase3a3_protocols(service.project_root))
    return programs


def _rename_group(prefix: str) -> str:
    if prefix.startswith("a2_"):
        return "a3_" + prefix[3:]
    return prefix


def _rename_spec(spec: Phase3A2RunSpec) -> Phase3A2RunSpec:
    return replace(
        spec,
        group_id=_rename_group(spec.group_id),
        run_id=_rename_group(spec.run_id),
    )


def build_phase3a3_instruments(
    service: Any,
    config: Phase3A3Config,
    *,
    split: str,
    n_instruments: int | None = None,
    augmented: bool = False,
) -> list[Phase3A2Instrument]:
    base = config.base_for(split, augmented=augmented)
    return build_phase3a2_instruments(
        service,
        base,
        split=split,
        n_instruments=n_instruments,
    )


def phase3a3_group_assignments(
    config: Phase3A3Config,
    *,
    split: str,
    instruments: Sequence[Phase3A2Instrument],
    n_groups: int,
    augmented: bool = False,
) -> list[dict[str, Any]]:
    base = config.base_for(split, augmented=augmented)
    rows = phase3a2_group_assignments(
        base,
        split=split,
        instruments=instruments,
        n_groups=n_groups,
    )
    for row in rows:
        row["group_id"] = _rename_group(str(row["group_id"]))
    return rows


def build_phase3a3_groups(
    project_root: str | Path,
    config: Phase3A3Config,
    *,
    split: str,
    instruments: Sequence[Phase3A2Instrument],
    protocols: dict[str, Any],
    n_groups: int,
    augmented: bool = False,
) -> list[Phase3A2RunSpec]:
    base = config.base_for(split, augmented=augmented)
    runs = build_phase3a2_groups(
        project_root,
        base,
        split=split,
        instruments=instruments,
        protocols=protocols,
        n_groups=n_groups,
    )
    return [_rename_spec(run) for run in runs]


def build_phase3a3_prior_specs(
    config: Phase3A3Config,
    *,
    split: str,
    instruments: Sequence[Phase3A2Instrument],
    protocols: dict[str, Any],
    augmented: bool = False,
) -> list[Phase3A2PriorSpec]:
    base = config.base_for(split, augmented=augmented)
    return build_phase3a2_prior_specs(
        base,
        split=split,
        instruments=instruments,
        protocols=protocols,
        seed_namespace="prior",
    )
