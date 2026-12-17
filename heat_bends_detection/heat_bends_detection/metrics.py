"""Detection-metric arithmetic and retention definitions."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

PRIMARY_METRIC = "mAP50_95_box"
SECONDARY_METRIC = "mAP50_box"
ARM_ORDER = ("base", "clean_ft", "drift_ft")
CONDITION_ORDER = ("clean", "program_A", "program_B")
SEVERITY_CONDITION_ORDER = ("clean", "mild", "medium", "severe")


def _metric(
    payload: Mapping[str, Any],
    dataset: str,
    arm: str,
    condition: str,
    key: str,
) -> Optional[float]:
    results = payload.get("results", {})
    if dataset not in results:
        return None
    arms = results[dataset]
    if arm not in arms:
        return None
    conditions = arms[arm]
    if condition not in conditions:
        return None
    value = conditions[condition].get(key)
    return None if value is None else float(value)


def build_detection_rows(
    payload: Mapping[str, Any],
    dataset: str,
    conditions: Sequence[str],
) -> List[Dict[str, Any]]:
    rows = []
    for arm in ARM_ORDER:
        for condition in conditions:
            if _metric(payload, dataset, arm, condition, PRIMARY_METRIC) is None:
                continue
            row = {
                "dataset": dataset,
                "arm": arm,
                "condition": condition,
                "M_mAP50_95_box": _metric(payload, dataset, arm, condition, PRIMARY_METRIC),
                "AP50_box": _metric(payload, dataset, arm, condition, SECONDARY_METRIC),
                "precision_box": _metric(payload, dataset, arm, condition, "precision_box"),
                "recall_box": _metric(payload, dataset, arm, condition, "recall_box"),
            }
            rows.append(row)
    return rows


def build_retention_rows(
    payload: Mapping[str, Any],
    dataset: str,
    conditions: Sequence[str],
) -> List[Dict[str, Any]]:
    rows = []
    for condition in conditions:
        base_m = _metric(payload, dataset, "base", condition, PRIMARY_METRIC)
        base_clean = _metric(payload, dataset, "base", "clean", PRIMARY_METRIC)
        clean_m = _metric(payload, dataset, "clean_ft", condition, PRIMARY_METRIC)
        clean_clean = _metric(payload, dataset, "clean_ft", "clean", PRIMARY_METRIC)
        drift_m = _metric(payload, dataset, "drift_ft", condition, PRIMARY_METRIC)
        drift_clean = _metric(payload, dataset, "drift_ft", "clean", PRIMARY_METRIC)

        g_base = None if base_m is None or base_clean is None else base_m - base_clean
        g_clean = None if clean_m is None or clean_clean is None else clean_m - clean_clean
        g_drift = None if drift_m is None or drift_clean is None else drift_m - drift_clean
        u = None if drift_m is None or clean_m is None else drift_m - clean_m
        r = None if g_drift is None or g_clean is None else g_drift - g_clean

        rows.append(
            {
                "dataset": dataset,
                "condition": condition,
                "M_base": base_m,
                "G_base": g_base,
                "M_clean_ft": clean_m,
                "G_clean_ft": g_clean,
                "M_drift_ft": drift_m,
                "G_drift_ft": g_drift,
                "U": u,
                "R": r,
                "retention_identified": bool(u is not None and r is not None),
            }
        )
    return rows


def historical_retention_reference() -> List[Dict[str, Any]]:
    return [
        {"condition": "clean", "base": 0.7508, "drift_ft": 0.8582},
        {"condition": "mild", "base": 0.7681, "drift_ft": 0.8657},
        {"condition": "medium", "base": 0.7433, "drift_ft": 0.8194},
        {"condition": "severe", "base": 0.7468, "drift_ft": 0.8285},
    ]
