"""Lightweight HiCFoundation expression probes (infrastructure only, no training runner)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch
import torch.nn as nn


class ProbeType(str, Enum):
    CENTRAL_PATCH = "central_patch"           # (B, 1024) -> 1
    CENTRAL_ROW_MEAN = "central_row_mean"     # mean over L -> (B, 1024) -> 1
    CENTRAL_ROW_ATTN = "central_row_attn"     # attention pool Lx1024 -> 1024 -> 1


@dataclass
class ProbeConfig:
    probe_type: ProbeType
    input_dim: int = 1024
    hidden_dim: int = 128
    use_mlp: bool = True  # False -> linear probe


class AttentionPool1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, L, D)
        scores = self.score(x).squeeze(-1)
        if lengths is not None:
            mask = torch.arange(x.size(1), device=x.device)[None, :] >= lengths[:, None]
            scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("bl,bld->bd", weights, x)


class ExpressionProbe(nn.Module):
    """
    Small downstream predictor: 1024 -> 128 -> 1 (or linear).

    Supports three representation modes from HiCF central tokens.
    """

    def __init__(self, config: ProbeConfig):
        super().__init__()
        self.config = config
        self.attn_pool = AttentionPool1D(config.input_dim) if config.probe_type == ProbeType.CENTRAL_ROW_ATTN else None
        if config.use_mlp:
            self.head = nn.Sequential(
                nn.Linear(config.input_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, 1),
            )
        else:
            self.head = nn.Linear(config.input_dim, 1)

    def encode_representation(
        self,
        central_patch: torch.Tensor | None = None,
        central_row: torch.Tensor | None = None,
        row_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ptype = self.config.probe_type
        if ptype == ProbeType.CENTRAL_PATCH:
            if central_patch is None:
                raise ValueError("central_patch required")
            return central_patch
        if central_row is None:
            raise ValueError("central_row required")
        if ptype == ProbeType.CENTRAL_ROW_MEAN:
            if row_lengths is not None:
                mask = torch.arange(central_row.size(1), device=central_row.device)[None, :] < row_lengths[:, None]
                masked = central_row * mask.unsqueeze(-1)
                return masked.sum(dim=1) / row_lengths[:, None].float().clamp(min=1)
            return central_row.mean(dim=1)
        if ptype == ProbeType.CENTRAL_ROW_ATTN:
            assert self.attn_pool is not None
            return self.attn_pool(central_row, row_lengths)
        raise ValueError(ptype)

    def forward(
        self,
        central_patch: torch.Tensor | None = None,
        central_row: torch.Tensor | None = None,
        row_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = self.encode_representation(central_patch, central_row, row_lengths)
        return self.head(feats).squeeze(-1)


def probe_experiment_protocol() -> dict[str, Any]:
    """Documented rules for future probe experiments."""
    return {
        "train_chromosomes_only": True,
        "hyperparameter_selection": "chr4 validation only",
        "test_chromosomes": ["chr5", "chr11", "chr14"],
        "test_use": "final_report_only_after_choices_fixed",
        "primary_metric_scope": "UNIQUE_5KB",
        "zero_expression_labels": "retained",
        "models_in_scope": ["hicfoundation_only"],
        "probe_types": [p.value for p in ProbeType],
        "predictor_architectures": {
            "mlp": "1024 -> 128 -> 1",
            "linear": "1024 -> 1",
        },
    }
