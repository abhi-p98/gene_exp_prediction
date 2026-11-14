"""LatentGate-Scalar — verified DirectionalGatedES (GES_SCALAR_C_E).

Source: experiments/scalar_gated_es_directional/scripts/directional.py
"""

from __future__ import annotations

import torch
from torch import nn

from .components import TRAIN_CFG, mlp_head

DIMS = {"C": 768, "H": 1024, "E": 1024}
# Finalized LatentGate only: target C conditioned on source E.
MODELS = {
    "GES_SCALAR_C_E": ("C", "E", True),
}


class DirectionalGatedES(nn.Module):
    """LatentGate-Scalar: residual gated update of target latent from source."""

    def __init__(self, target: str, source: str, gated: bool = True):
        super().__init__()
        if target not in DIMS or source not in DIMS or target == source:
            raise ValueError(f"Invalid target/source: {target}, {source}")
        self.target, self.source, self.gated = target, source, gated
        d = 256
        self.adapter_target = nn.Sequential(nn.Linear(DIMS[target], d), nn.LayerNorm(d), nn.ReLU())
        self.adapter_source = nn.Sequential(nn.Linear(DIMS[source], d), nn.LayerNorm(d), nn.ReLU())
        if gated:
            self.gate = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
            self.delta = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.head = mlp_head(d * 2, float(TRAIN_CFG["dropout"]))
        if gated:
            nn.init.zeros_(self.delta[-1].weight)
            nn.init.zeros_(self.delta[-1].bias)
            nn.init.constant_(self.gate[-1].bias, float(TRAIN_CFG["gate_bias_init"]))

    def forward(self, target, source, return_parts: bool = False):
        zt, zs = self.adapter_target(target), self.adapter_source(source)
        parts = {"target": zt, "source": zs}
        if self.gated:
            gate = torch.sigmoid(self.gate(zs))
            delta = self.delta(zs)
            residual = gate * delta
            fused = zt + residual
            parts.update(gate=gate, delta=delta, residual=residual)
        else:
            fused = zt
        parts["fused"] = fused
        pred = self.head(torch.cat([fused, zs], dim=-1)).squeeze(-1)
        return (pred, parts) if return_parts else pred


def make_model(name: str) -> DirectionalGatedES:
    if name not in MODELS:
        raise ValueError(f"Unsupported LatentGate architecture: {name}")
    return DirectionalGatedES(*MODELS[name])
