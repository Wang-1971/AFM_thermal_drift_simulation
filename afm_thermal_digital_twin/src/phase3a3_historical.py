"""Historical Phase 3A.2 rechecks for Phase 3A.3.

This module recomputes the preserved Phase 3A.2 numbers from unrounded per-run
and per-group artifacts.  It does not rerun or modify the Phase 3A.2 simulation
and never reads a sealed protocol.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .phase3_simulation import stable_seed
from .phase3a2_analysis import _bootstrap_mean_ci, _cluster_bootstrap_mean_ci
from .phase3a3_analysis import _leave_one_out, _two_way_cluster_bootstrap_ci


def _recompute_comparison(
    frame: pd.DataFrame,
    *,
    name: str,
    replicates: int = 2000,
    seed: int = 203302,
    confidence: float = 0.95,
) -> dict[str, Any]:
    values = frame["improvement_nm"].to_numpy(dtype=float)
    instruments = frame["instrument_id"].astype(str).to_numpy()
    protocols = frame["protocol_name"].astype(str).to_numpy()
    low, high = _bootstrap_mean_ci(
        values,
        replicates=replicates,
        seed=int(stable_seed(seed, name)),
        confidence=confidence,
    )
    ilow, ihigh = _cluster_bootstrap_mean_ci(
        values,
        instruments,
        replicates=replicates,
        seed=int(stable_seed(seed, "cluster", name)),
        confidence=confidence,
    )
    plow, phigh = _cluster_bootstrap_mean_ci(
        values,
        protocols,
        replicates=replicates,
        seed=int(stable_seed(seed, "protocol_cluster", name)),
        confidence=confidence,
    )
    tlow, thigh = _two_way_cluster_bootstrap_ci(
        frame,
        replicates=replicates,
        seed=int(stable_seed(seed, "two_way", name)),
        confidence=confidence,
    )
    return {
        "comparison": name,
        "n_groups": int(len(frame)),
        "n_instruments": int(len(np.unique(instruments))),
        "n_protocols": int(len(np.unique(protocols))),
        "mean_improvement_nm": float(np.mean(values)),
        "median_improvement_nm": float(np.median(values)),
        "win_count": int(np.sum(values > 0.0)),
        "win_fraction": float(np.mean(values > 0.0)),
        "worst_group_improvement_nm": float(np.min(values)),
        "best_group_improvement_nm": float(np.max(values)),
        "group_ci_low_nm": float(low),
        "group_ci_high_nm": float(high),
        "instrument_cluster_ci_low_nm": float(ilow),
        "instrument_cluster_ci_high_nm": float(ihigh),
        "protocol_cluster_ci_low_nm": float(plow),
        "protocol_cluster_ci_high_nm": float(phigh),
        "two_way_cluster_ci_low_nm": float(tlow),
        "two_way_cluster_ci_high_nm": float(thigh),
        "leave_one_out": _leave_one_out(frame),
    }


def run_phase3a3_historical(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    audit_dir = root / "results" / "phase3a3" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    group_improvements = pd.read_csv(
        root / "results" / "phase3a2" / "statistics" / "group_improvements.csv"
    )
    assignments = pd.read_csv(
        root / "results" / "phase3a2" / "evaluation" / "group_assignments.csv"
    )
    assignments = assignments[assignments["split"] == "evaluation"]
    comparison_summary = pd.read_csv(
        root / "results" / "phase3a2" / "statistics" / "comparison_summary.csv"
    ).set_index("comparison")
    metrics = pd.read_csv(
        root / "results" / "phase3a2" / "evaluation" / "evaluation_metrics.csv"
    )
    acceptance = pd.read_csv(
        root / "results" / "phase3a2" / "statistics" / "rule_acceptance_summary.csv"
    )
    prior = pd.read_csv(
        root / "results" / "phase3a2" / "evaluation" / "prior_calibration.csv"
    )
    a2_audit = json.loads(
        (root / "results" / "phase3a2" / "audit" / "phase3a2_audit.json").read_text(
            encoding="utf-8"
        )
    )
    rows: list[dict[str, Any]] = []
    for name, group in group_improvements.groupby("comparison", sort=True):
        merged = group.merge(
            assignments[
                ["group_id", "protocol_name", "temperature_seed", "sample_seed", "reference_seed"]
            ],
            on="group_id",
            how="left",
            validate="many_to_one",
        )
        recomputed = _recompute_comparison(
            merged,
            name=str(name),
            replicates=2000,
            seed=203302,
            confidence=0.95,
        )
        reported = comparison_summary.loc[str(name)] if str(name) in comparison_summary.index else None
        delta = {}
        if reported is not None:
            delta = {
                "reported_mean_improvement_nm": float(reported["mean_improvement_nm"]),
                "mean_delta_nm": float(recomputed["mean_improvement_nm"] - float(reported["mean_improvement_nm"])),
                "reported_group_ci_low_nm": float(reported["group_ci_low_nm"]),
                "reported_group_ci_high_nm": float(reported["group_ci_high_nm"]),
                "group_ci_low_delta_nm": float(recomputed["group_ci_low_nm"] - float(reported["group_ci_low_nm"])),
                "group_ci_high_delta_nm": float(recomputed["group_ci_high_nm"] - float(reported["group_ci_high_nm"])),
                "reported_reproduction_pass": bool(
                    abs(recomputed["mean_improvement_nm"] - float(reported["mean_improvement_nm"]))
                    <= 1.0e-12
                    and abs(recomputed["group_ci_low_nm"] - float(reported["group_ci_low_nm"]))
                    <= 1.0e-9
                    and abs(recomputed["group_ci_high_nm"] - float(reported["group_ci_high_nm"]))
                    <= 1.0e-9
                ),
            }
        rows.append({**recomputed, **delta})
    recheck = pd.DataFrame(rows)

    # Shared instrument/protocol structure of the Phase 3A.2 evaluation.
    instrument_counts = assignments.groupby("instrument_id")["protocol_name"].nunique()
    protocol_counts = assignments.groupby("protocol_name")["instrument_id"].nunique()
    seed_columns = ["temperature_seed", "sample_seed", "reference_seed"]
    shared = {
        "n_groups": int(len(assignments)),
        "n_instruments": int(instrument_counts.size),
        "n_protocols": int(protocol_counts.size),
        "protocols_per_instrument": {str(k): int(v) for k, v in instrument_counts.items()},
        "instruments_per_protocol": {str(k): int(v) for k, v in protocol_counts.items()},
        "crossed_instrument_protocol": bool(
            (instrument_counts == protocol_counts.size).all()
            and (protocol_counts == instrument_counts.size).all()
        ),
        "unique_group_seed_counts": {
            column: int(assignments[column].nunique()) for column in seed_columns
        },
        "noise_seeds_unique_per_group": bool(
            all(assignments[column].nunique() == len(assignments) for column in seed_columns)
        ),
        "instrument_shared_within_instrument": True,
        "protocol_shared_within_protocol": True,
        "protocol_program_fixed": True,
        "i0_groups": int((assignments["instrument_id"] == "I0").sum()),
        "shared_random_factors_note": (
            "Groups are crossed by random instrument realization and fixed protocol "
            "program. Within an instrument, thermal/coupling realization is shared; "
            "within a protocol, the program implementation is shared. Noise and truth "
            "seeds are group-specific. The 30 groups are not independent replicates "
            "of both factors."
        ),
    }

    # The A1/F3 acceptance denominator and accepted/fallback errors.
    stable_f3 = metrics[
        (metrics["experiment"] == "stability")
        & (metrics["measurement_role"] == "primary")
        & (metrics["category"] == "stable")
        & (metrics["strategy"] == "F3_online_prior")
    ]
    accepted_mask = ~stable_f3["fallback"].astype(bool)
    f3_acceptance = {
        "scenario": "Phase 3A.2 stable category, primary frame, four strength levels",
        "n_runs": int(len(stable_f3)),
        "n_groups": int(stable_f3["group_id"].nunique()),
        "n_strength_levels": int(stable_f3["level_name"].nunique()),
        "n_accepted": int(accepted_mask.sum()),
        "acceptance_rate": float(accepted_mask.mean()) if len(stable_f3) else float("nan"),
        "mean_error_accepted_nm": float(stable_f3.loc[accepted_mask, "pixel_rmse_xy_nm"].mean())
        if accepted_mask.any()
        else float("nan"),
        "mean_error_fallback_nm": float(
            stable_f3.loc[~accepted_mask, "pixel_rmse_xy_nm"].mean()
        )
        if (~accepted_mask).any()
        else float("nan"),
        "mean_error_all_nm": float(stable_f3["pixel_rmse_xy_nm"].mean()),
        "reported_summary": acceptance.to_dict(orient="records"),
        "note": (
            "Accepted/fallback errors are subset means over the 120 stable primary-frame "
            "runs, not over the stable nominal level alone. This is the denominator of "
            "the 6.7% A1/F3 acceptance figure."
        ),
    }

    # F0/F1/base provenance at stable matched, including the prior calibration.
    provenance: dict[str, Any] = {}
    for level in ["matched", "weak", "nominal", "stronger"]:
        selected = metrics[
            (metrics["experiment"] == "stability")
            & (metrics["measurement_role"] == "primary")
            & (metrics["category"] == "stable")
            & (metrics["level_name"] == level)
        ]
        level_rows = {}
        for strategy in ["F0_nominal", "F1_prior", "F3_online_prior", "M3_matched_base"]:
            subset = selected[selected["strategy"] == strategy]
            level_rows[strategy] = float(subset["pixel_rmse_xy_nm"].mean())
        # Group-level F1 vs F0 for the stable level.
        p = selected.pivot_table(
            index="group_id", columns="strategy", values="pixel_rmse_xy_nm"
        )
        provenance[level] = {
            "mean_rmse_nm": level_rows,
            "f1_vs_f0_mean_improvement_nm": float((p["F0_nominal"] - p["F1_prior"]).mean()),
            "f1_vs_f0_win_count": int((p["F0_nominal"] > p["F1_prior"]).sum()),
            "f1_vs_base_mean_gap_nm": float(
                (p["F1_prior"] - p["M3_matched_base"]).mean()
            ),
            "f0_vs_base_mean_gap_nm": float(
                (p["F0_nominal"] - p["M3_matched_base"]).mean()
            ),
            "f3_vs_f1_mean_improvement_nm": float(
                (p["F1_prior"] - p["F3_online_prior"]).mean()
            ),
            "prior_a_mean_range": [
                float(prior[prior["level_name"] == level]["a_mean"].min()),
                float(prior[prior["level_name"] == level]["a_mean"].max()),
            ],
            "prior_a_std_range": [
                float(prior[prior["level_name"] == level]["a_std"].min()),
                float(prior[prior["level_name"] == level]["a_std"].max()),
            ],
        }
    provenance["prior_calibration"] = {
        "runs_per_key": 4,
        "protocols": ["P1", "P2", "P3", "P6"],
        "duration_per_key_s": 3840.0,
        "i0_a_mean_by_level": {
            str(row["level_name"]): float(row["a_mean"])
            for _, row in prior[prior["instrument_id"] == "I0"].iterrows()
        },
        "note": (
            "F1 uses the completed prior-run mean at the instrument and declared stable "
            "level. The matched prior a-mean is near zero; F0 fixes a=1, so F1's matched "
            "gain over F0 is a prior-information effect. F1's residual gap to the true "
            "matched base is reported separately."
        ),
    }

    payload = {
        "phase": "3A.3",
        "kind": "phase3a2_historical_recheck",
        "method": "recomputed from unrounded Phase 3A.2 per-run/per-group artifacts; Phase 3A.2 simulation not rerun",
        "n_comparisons_recomputed": int(len(recheck)),
        "all_reported_means_reproduced": bool(
            all(bool(item) for item in recheck.get("reported_reproduction_pass", pd.Series(dtype=bool)).dropna())
        ),
        "comparisons": recheck.to_dict(orient="records"),
        "shared_random_factors": shared,
        "f3_a1_acceptance": f3_acceptance,
        "f0_f1_base_provenance": provenance,
        "phase3a2_audit": {
            "reproduction_pass": bool(a2_audit["phase3a1_reproduction"]["reproduction_pass"]),
            "original_phase3a_outputs_preserved": bool(
                a2_audit["preservation"]["original_phase3a_outputs_preserved"]
            ),
            "sealed_protocols_accessed": bool(
                a2_audit["preservation"]["sealed_protocols_accessed"]
            ),
            "preserved_3a_cache_discrepancy": a2_audit["cache_audit"][
                "preserved_phase3a_cache_discrepancy"
            ],
            "history_aware_cache": a2_audit["cache_audit"][
                "history_aware_temperature_cache"
            ],
        },
        "recompute_vs_rerun": (
            "All numbers here are recomputed from stored Phase 3A.2 artifacts. "
            "No Phase 3A.2 simulation, evaluation, or sealed protocol was rerun."
        ),
        "sealed_protocols_accessed": False,
    }
    (audit_dir / "historical_phase3a2_recheck.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    recheck.to_csv(audit_dir / "historical_phase3a2_comparisons.csv", index=False)
    return payload
