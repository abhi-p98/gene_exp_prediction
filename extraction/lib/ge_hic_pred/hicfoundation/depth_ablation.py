"""Compare HiCFoundation embeddings across depth-conditioning modes (no inference runner)."""

from __future__ import annotations

from typing import Any

import torch

from ge_hic_pred.hicfoundation.depth_control import CountMode, resolve_total_count


def compare_embedding_pair(
    emb_native: torch.Tensor,
    emb_control: torch.Tensor,
) -> dict[str, float]:
    """Cosine similarity, L2 distance, and norm change between two embeddings."""
    a = emb_native.flatten().float()
    b = emb_control.flatten().float()
    cos = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-8))
    l2 = float((a - b).norm())
    norm_a = float(a.norm())
    norm_b = float(b.norm())
    norm_change = float(norm_b - norm_a)
    norm_change_rel = float(norm_change / (norm_a + 1e-8))
    mae = float((a - b).abs().mean())
    return {
        "cosine_similarity": cos,
        "l2_distance": l2,
        "mae": mae,
        "norm_native": norm_a,
        "norm_control": norm_b,
        "norm_change": norm_change,
        "norm_change_relative": norm_change_rel,
    }


def depth_ablation_plan(
    conditions: list[str],
    control_mode: CountMode | str = CountMode.FIXED_MEDIAN,
) -> dict[str, Any]:
    """
    Plan depth ablation: native vs control count_mode per condition.

    Does not run inference; records resolved count scalars and metric schema.
    """
    per_condition = {}
    for cond in conditions:
        native = resolve_total_count(cond, CountMode.NATIVE)
        control = resolve_total_count(cond, control_mode)
        per_condition[cond] = {
            "native": native,
            "control": control,
            "metrics_to_compute": [
                "cosine_similarity",
                "l2_distance",
                "mae",
                "norm_change",
                "norm_change_relative",
            ],
            "report_by": ["condition", "split", "is_unique_5kb"],
        }
    return {
        "primary_mode": CountMode.NATIVE.value,
        "control_mode": CountMode(control_mode).value,
        "fixed_reference_available": True,
        "fixed_reference_role": "debugging_only",
        "per_condition": per_condition,
    }
