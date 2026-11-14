"""OutputGate architectures — verified ScalarFusion (SG_HE_C, SG_CE_H).

Source: experiments/scalar_gated_three_modality/scripts/models.py
"""

from __future__ import annotations

import torch
from torch import nn

from .components import GATE_CONFIG, TRAIN_CFG, make_adapter, make_fusion_head

DIMS = {"C": 768, "H": 1024, "E": 1024}
# Finalized OutputGate cores only.
CORES = {
    "SG_CE_H": ("CE", "H"),
    "SG_HE_C": ("HE", "C"),
}


def _gate(in_dim: int, out_dim: int) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(in_dim, GATE_CONFIG["gate_hidden_dim"]),
        nn.GELU(),
        nn.Dropout(TRAIN_CFG["dropout"]),
        nn.Linear(GATE_CONFIG["gate_hidden_dim"], out_dim),
    )
    nn.init.normal_(net[-1].weight, std=GATE_CONFIG["gate_final_weight_std"])
    nn.init.constant_(net[-1].bias, GATE_CONFIG["gate_final_bias"])
    return net


class ScalarFusion(nn.Module):
    """OutputGate: gated core modalities + optional gated correction modality."""

    def __init__(self, name: str):
        super().__init__()
        if name not in CORES:
            raise ValueError(f"Unsupported OutputGate architecture: {name}")
        self.core, self.correction = CORES[name]
        self.modalities = self.core + self.correction
        self.adapters = nn.ModuleDict(
            {m: make_adapter(DIMS[m], 256, TRAIN_CFG["dropout"]) for m in self.modalities}
        )
        core_dim = 256 * len(self.core)
        self.core_gate = _gate(core_dim, len(self.core))
        self.head = make_fusion_head(core_dim, TRAIN_CFG["dropout"])
        self.corr_gate = _gate(core_dim + 256, 1)
        self.corr_head = make_fusion_head(core_dim + 256, TRAIN_CFG["dropout"])
        nn.init.zeros_(self.corr_head[-1].weight)
        nn.init.zeros_(self.corr_head[-1].bias)

    def forward(self, inputs, return_parts: bool = False):
        if inputs.ndim != 2 or inputs.shape[1] != sum(DIMS.values()):
            raise ValueError("Expected [batch, 2816] in C,H,E order")
        raw = dict(zip(DIMS, inputs.split(tuple(DIMS.values()), dim=-1)))
        z = {m: self.adapters[m](raw[m]) for m in self.modalities}
        core = torch.cat([z[m] for m in self.core], dim=-1)
        g = torch.sigmoid(self.core_gate(core))
        gates = {m: g[:, i] for i, m in enumerate(self.core)}
        core = torch.cat([g[:, i : i + 1] * z[m] for i, m in enumerate(self.core)], dim=-1)
        base = self.head(core).squeeze(-1)
        joined = torch.cat([core, z[self.correction]], dim=-1)
        g_corr = torch.sigmoid(self.corr_gate(joined)).squeeze(-1)
        delta = self.corr_head(joined).squeeze(-1)
        gates[self.correction] = g_corr
        pred = base + g_corr * delta
        parts = {"base": base, "gates": gates, "delta": delta}
        return (pred, parts) if return_parts else pred


def make_model(name: str) -> ScalarFusion:
    return ScalarFusion(name)
