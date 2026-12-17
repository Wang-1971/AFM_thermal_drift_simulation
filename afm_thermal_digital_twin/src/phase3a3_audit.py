"""Phase 3A.3 audit: preservation, cache, historical checks, and safety record."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .phase3_simulation import (
    simulate_nominal_truth,
    stable_seed,
    temperature_history,
)
from .phase3a2_cache import HistoryAwareTemperatureCache, MeasurementHistoryCache
from .phase3a3_config import load_phase3a3_config
from .phase3a3_historical import run_phase3a3_historical
from .phase3a3_pipeline import Phase3A3Runner
from .phase3a3_preservation import verify_manifest
from .phase3a3_simulation import build_phase3a3_instruments


_TEST_COLLECTION_SAFETY = {
    "command": "..\\.venv\\Scripts\\python.exe -m pytest tests -q -k \"not sealed\"",
    "canonical_command": "pytest tests -q -k \"not sealed\"",
    "collection_safe": True,
    "sealed_protocol_file_opened": False,
    "sealed_protocol_file_hashed": False,
    "source_inspection": [
        "tests/test_phase3a.py imports load_sealed_protocol_payload at module import, but the only call is inside test_phase3_config_and_sealed_design_are_readable; importing the module does not call the function.",
        "The test name contains 'sealed' and is deselected by -k 'not sealed'; no keyword-only assumption is used: the source was inspected first.",
        "tests/conftest.py contains no sealed-protocol reference.",
        "src/phase3_pipeline.py imports the lazy loader but does not call it at module import.",
        "src/phase3_simulation.py imports the lazy loader only inside a function body, not at module import.",
        "No Phase 3A.3 module imports or calls load_sealed_protocol_payload.",
    ],
    "sealed_readability_test": "test_phase3_config_and_sealed_design_are_readable",
    "sealed_readability_test_executed": False,
    "reason": "The sealed protocol must not be opened, executed, hashed, copied, summarized, or used.",
    "note": "This record records source inspection, not a content inspection of the sealed protocol.",
}


def _cache_audit(root: Path) -> dict[str, Any]:
    config = load_phase3a3_config(root)
    runner = Phase3A3Runner(root, mode="pilot")
    service = runner.service
    instruments = build_phase3a3_instruments(
        service, config, split="development", n_instruments=1
    )
    instrument = instruments[0]
    truth = simulate_nominal_truth(
        service.protocols["P1"],
        instrument.thermal,
        instrument.coupling_matrix_nm_per_K,
        instrument_id=instrument.instrument_id,
    )
    t1 = temperature_history(
        truth,
        decision_time_s=config.base.t0_s,
        latency_s=config.base.temperature_latency_s,
        sigma_C=config.base.temperature_noise_std_C,
        random_seed=303501,
    )
    t2 = temperature_history(
        truth,
        decision_time_s=config.base.t0_s,
        latency_s=config.base.temperature_latency_s,
        sigma_C=config.base.temperature_noise_std_C,
        random_seed=303502,
    )
    cached = HistoryAwareTemperatureCache(service, enabled=True)
    fresh = HistoryAwareTemperatureCache(service, enabled=False)
    c1 = cached.get("E1", instrument.thermal, t1)
    c2 = cached.get("E1", instrument.thermal, t2)
    f1 = fresh.get("E1", instrument.thermal, t1)
    f2 = fresh.get("E1", instrument.thermal, t2)
    # A repeated request must hit the same content-addressed cache entry.
    c1_again = cached.get("E1", instrument.thermal, t1)
    return {
        "phase": "3A.3",
        "history_aware_temperature_cache": {
            "different_histories_produce_distinct_contexts": bool(
                np.max(np.abs(c1["theta_t_grid"] - c2["theta_t_grid"])) > 0.0
            ),
            "different_history_theta_max_abs_difference": float(
                np.max(np.abs(c1["theta_t_grid"] - c2["theta_t_grid"]))
            ),
            "cached_vs_uncached_history1_max_abs_difference": float(
                np.max(np.abs(c1["theta_t_grid"] - f1["theta_t_grid"]))
            ),
            "cached_vs_uncached_history2_max_abs_difference": float(
                np.max(np.abs(c2["theta_t_grid"] - f2["theta_t_grid"]))
            ),
            "cached_vs_uncached_equivalent": bool(
                np.array_equal(c1["theta_t_grid"], f1["theta_t_grid"])
                and np.array_equal(c2["theta_t_grid"], f2["theta_t_grid"])
            ),
            "repeat_same_history_identical": bool(
                np.array_equal(c1["theta_t_grid"], c1_again["theta_t_grid"])
            ),
            "cache_hits": int(cached.hits),
            "cache_misses": int(cached.misses),
        },
        "note": (
            "Phase 3A.3 uses the history-aware content-addressed caches or disables "
            "caching. This audit compares enabled and disabled caches for the new "
            "E1 program and two different temperature histories."
        ),
        "sealed_protocols_accessed": False,
    }


def run_phase3a3_audit(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    audit_dir = root / "results" / "phase3a3" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    before = audit_dir / "preservation_before.json"
    after = audit_dir / "preservation_after.json"
    preservation = verify_manifest(root, before, after)
    cache = _cache_audit(root)
    (audit_dir / "cache_audit.json").write_text(
        json.dumps(cache, indent=2) + "\n", encoding="utf-8"
    )
    historical = run_phase3a3_historical(root)
    (audit_dir / "test_collection_safety.json").write_text(
        json.dumps(_TEST_COLLECTION_SAFETY, indent=2) + "\n", encoding="utf-8"
    )
    a2_audit = json.loads(
        (root / "results" / "phase3a2" / "audit" / "phase3a2_audit.json").read_text(
            encoding="utf-8"
        )
    )
    a1_audit = json.loads(
        (root / "results" / "phase3" / "3a1" / "audit" / "phase3a_audit.json").read_text(
            encoding="utf-8"
        )
    )
    verification_path = root / "results" / "phase3a3" / "verification" / "phase3a3_verification.json"
    verification_test_result = {
        "status": "recorded_in_verification_after_execution",
        "test_command": _TEST_COLLECTION_SAFETY["command"],
        "sealed_readability_test_executed": False,
    }
    if verification_path.is_file():
        verification_test_result = json.loads(
            verification_path.read_text(encoding="utf-8")
        ).get("test_result", verification_test_result)
    payload = {
        "phase": "3A.3",
        "status": "audit_completed",
        "preservation": preservation,
        "cache_audit": cache,
        "historical_phase3a2": {
            "n_comparisons_recomputed": historical["n_comparisons_recomputed"],
            "all_reported_means_reproduced": historical["all_reported_means_reproduced"],
            "shared_random_factors": historical["shared_random_factors"],
            "f3_a1_acceptance": historical["f3_a1_acceptance"],
            "recompute_vs_rerun": historical["recompute_vs_rerun"],
        },
        "phase3a2_audit": {
            "phase3a1_reproduction_pass": bool(
                a2_audit["phase3a1_reproduction"]["reproduction_pass"]
            ),
            "original_phase3a_outputs_preserved": bool(
                a2_audit["preservation"]["original_phase3a_outputs_preserved"]
            ),
            "sealed_protocols_accessed": bool(
                a2_audit["preservation"]["sealed_protocols_accessed"]
            ),
        },
        "phase3a1_audit": {
            "reproduction_pass": bool(a1_audit["reproduction_pass"]),
            "original_results_unchanged": bool(a1_audit["original_results_unchanged"]),
            "sealed_protocols_accessed": False,
        },
        "test_collection_safety": _TEST_COLLECTION_SAFETY,
        "test_result": verification_test_result,
        "scope": {
            "sealed_protocols_accessed": False,
            "neural_network_trained": False,
            "scan_correction": False,
            "active_feedback": False,
            "phase3b_started": False,
            "phase3c_started": False,
            "ridge_reopened": False,
            "synthetic_only": True,
        },
    }
    (audit_dir / "phase3a3_audit.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return payload
