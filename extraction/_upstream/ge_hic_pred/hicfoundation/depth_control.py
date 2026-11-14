"""HiCFoundation depth-conditioning control for inference ablations."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from ge_hic_pred.constants import REPO_ROOT
from ge_hic_pred.hicfoundation.preprocess import TOTAL_COUNT_CACHE, load_total_count_cache


class CountMode(str, Enum):
    NATIVE = "native"
    FIXED_MEDIAN = "fixed_median"
    FIXED_REFERENCE = "fixed_reference"


def _load_cache() -> dict[str, Any]:
    if not TOTAL_COUNT_CACHE.is_file():
        return {}
    return json.loads(TOTAL_COUNT_CACHE.read_text())


def median_native_total_count(conditions: list[str] | None = None) -> float:
    cache = _load_cache()
    conds = conditions or sorted(cache.keys())
    vals = [float(cache[c]["total_count"]) for c in conds if c in cache]
    if not vals:
        raise ValueError("No total_count cache entries found")
    return float(np.median(vals))


def resolve_total_count(
    condition: str,
    count_mode: CountMode | str = CountMode.NATIVE,
    reference_condition: str = "dmso",
    reference_value: float | None = None,
    median_conditions: list[str] | None = None,
) -> dict[str, Any]:
    """
    Resolve HiCFoundation depth-conditioning scalar for inference.

    The model receives ``log10(total_count)`` internally (see vendored
    Vision_Transformer_count.forward_features). This wrapper records the exact
    numeric values passed at our boundary.

    Modes:
      - native: per-condition genome-wide observed contact sum from cache
      - fixed_median: median native total_count across pilot conditions
      - fixed_reference: native total_count of ``reference_condition`` (default DMSO)
    """
    mode = CountMode(count_mode)
    native = load_total_count_cache(condition)
    if native is None:
        raise ValueError(f"No cached total_count for condition={condition}")

    if mode == CountMode.NATIVE:
        used = float(native)
        provenance = f"native:{condition}"
    elif mode == CountMode.FIXED_MEDIAN:
        used = median_native_total_count(median_conditions)
        provenance = "fixed_median:pilot_conditions"
    elif mode == CountMode.FIXED_REFERENCE:
        ref = reference_value if reference_value is not None else load_total_count_cache(reference_condition)
        if ref is None:
            raise ValueError(f"No cached total_count for reference_condition={reference_condition}")
        used = float(ref)
        provenance = f"fixed_reference:{reference_condition}"
    else:
        raise ValueError(mode)

    log10_used = float(np.log10(used))
    return {
        "condition": condition,
        "count_mode": mode.value,
        "native_total_count": float(native),
        "used_total_count": used,
        "used_log10_total_count": log10_used,
        "provenance": provenance,
        "note": "Model forward uses torch.log10(used_total_count) for count embedding.",
    }


def depth_control_report(
    conditions: list[str] | None = None,
    reference_condition: str = "dmso",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Record depth-conditioning values for all modes × conditions (no inference)."""
    cache = _load_cache()
    conds = conditions or sorted(cache.keys())
    median_val = median_native_total_count(conds)
    per_condition = {}
    for cond in conds:
        per_condition[cond] = {
            "native": resolve_total_count(cond, CountMode.NATIVE),
            "fixed_median": resolve_total_count(cond, CountMode.FIXED_MEDIAN, median_conditions=conds),
            "fixed_reference": resolve_total_count(
                cond, CountMode.FIXED_REFERENCE, reference_condition=reference_condition
            ),
        }
    report = {
        "median_native_total_count": median_val,
        "median_native_log10": float(np.log10(median_val)),
        "reference_condition": reference_condition,
        "per_condition": per_condition,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
