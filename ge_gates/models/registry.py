"""Registry for the three finalized architectures."""

from __future__ import annotations

import numpy as np

from . import latent_gate, output_gate
from .components import set_seed

DIMS = {"C": 768, "H": 1024, "E": 1024}

# (family, target_or_core, source_or_correction, trainable_params)
SPECS = {
    "GES_SCALAR_C_E": ("LatentGate-Scalar", "C", "E", 822274),
    "SG_HE_C": ("OutputGate", "HE", "C", 1446405),
    "SG_CE_H": ("OutputGate", "CE", "H", 1446405),
}


def make_model(name: str, seed: int = 42):
    if name not in SPECS:
        raise ValueError(f"Not a finalized architecture: {name}. Choose from {list(SPECS)}")
    set_seed(seed)
    if name.startswith("GES_"):
        return latent_gate.make_model(name)
    return output_gate.make_model(name)


def predict(model, name: str, arrays: dict, rows, device):
    from ge_gates.trainer.train import predict_flat, predict_pair

    if name.startswith("GES_"):
        _, target, source, _ = SPECS[name]
        return predict_pair(model, arrays[target][rows], arrays[source][rows], device).astype(np.float64)
    x = np.concatenate([arrays[k][rows] for k in DIMS], axis=1)
    return predict_flat(model, x, device).astype(np.float64)
