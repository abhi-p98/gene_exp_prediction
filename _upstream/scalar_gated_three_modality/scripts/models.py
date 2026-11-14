"""Scalar-gated fusion; all new models use the same validated adapters/heads."""

import torch
from torch import nn

from shared import CONFIG, TRAIN_CFG, f1c, locked

DIMS = {"C": 768, "H": 1024, "E": 1024}
CORES = {"SG_CH_E": ("CH", "E"), "SG_CE_H": ("CE", "H"), "SG_HE_C": ("HE", "C")}


def gate(in_dim, out_dim):
    net = nn.Sequential(nn.Linear(in_dim, CONFIG["gate_hidden_dim"]), nn.GELU(),
                        nn.Dropout(TRAIN_CFG["dropout"]),
                        nn.Linear(CONFIG["gate_hidden_dim"], out_dim))
    nn.init.normal_(net[-1].weight, std=CONFIG["gate_final_weight_std"])
    nn.init.constant_(net[-1].bias, CONFIG["gate_final_bias"])
    return net


class ScalarFusion(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name in CORES:
            self.core, self.correction = CORES[name]
            self.modalities = self.core + self.correction
            gated = True
        elif name == "SG_CHE_DIRECT":
            self.core, self.correction, self.modalities = "CHE", None, "CHE"
            gated = True
        elif name in ("SG_CH", "SG_CE", "SG_HE", "CONCAT_CH", "CONCAT_CE", "CONCAT_HE", "CONCAT_CHE"):
            self.core = name.split("_")[1]
            self.correction, self.modalities = None, self.core
            gated = name.startswith("SG_")
        else:
            raise ValueError(f"Unknown architecture: {name}")
        self.adapters = nn.ModuleDict({
            m: f1c.make_adapter(DIMS[m], 256, TRAIN_CFG["dropout"]) for m in self.modalities
        })
        core_dim = 256 * len(self.core)
        self.core_gate = gate(core_dim, len(self.core)) if gated else None
        self.head = f1c.make_fusion_head(core_dim, TRAIN_CFG["dropout"])
        if self.correction:
            self.corr_gate = gate(core_dim + 256, 1)
            self.corr_head = f1c.make_fusion_head(core_dim + 256, TRAIN_CFG["dropout"])
            nn.init.zeros_(self.corr_head[-1].weight)
            nn.init.zeros_(self.corr_head[-1].bias)

    def forward(self, inputs, return_parts=False):
        if inputs.ndim != 2 or inputs.shape[1] != sum(DIMS.values()):
            raise ValueError("Expected [batch,2816] in C,H,E order")
        raw = dict(zip(DIMS, inputs.split(tuple(DIMS.values()), dim=-1)))
        z = {m: self.adapters[m](raw[m]) for m in self.modalities}
        core = torch.cat([z[m] for m in self.core], dim=-1)
        gates = {}
        if self.core_gate is not None:
            g = torch.sigmoid(self.core_gate(core))
            gates = {m: g[:, i] for i, m in enumerate(self.core)}
            core = torch.cat([g[:, i:i+1] * z[m] for i, m in enumerate(self.core)], dim=-1)
        base = self.head(core).squeeze(-1)
        pred = base
        parts = {"base": base, "gates": gates}
        if self.correction:
            joined = torch.cat([core, z[self.correction]], dim=-1)
            g = torch.sigmoid(self.corr_gate(joined)).squeeze(-1)
            delta = self.corr_head(joined).squeeze(-1)
            gates[self.correction] = g
            parts["delta"] = delta
            pred = base + g * delta
        return (pred, parts) if return_parts else pred


def make_model(name):
    if name == "Gated_ES":
        return locked.CondGated(mix_dim=1024, dropout=TRAIN_CFG["dropout"])
    return ScalarFusion(name)
