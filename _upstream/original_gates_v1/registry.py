"""Read-only registry of the original gates, never the aggregation ablations."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FE = ROOT.parents[1]
REPO = FE.parent
sys.dont_write_bytecode = True
if str(FE) not in sys.path:
    sys.path.insert(0, str(FE))

from fe.models import locked  # noqa: E402

THREE = REPO / "experiments/scalar_gated_three_modality"
DIRECTIONAL = REPO / "experiments/scalar_gated_es_directional"
DIMS = {"C": 768, "H": 1024, "E": 1024}
SPECS = {
    "SG_CE": ("FeatureGate", "CE", "", 756483),
    "SG_CH": ("FeatureGate", "CH", "", 756483),
    "SG_HE": ("FeatureGate", "HE", "", 822019),
    "SG_CHE_DIRECT": ("FeatureGate", "CHE", "", 1150724),
    "SG_CH_E": ("OutputGate", "CH", "E", 1446405),
    "SG_CE_H": ("OutputGate", "CE", "H", 1446405),
    "SG_HE_C": ("OutputGate", "HE", "C", 1446405),
    "GES_SCALAR_C_E": ("LatentGate-Scalar", "C", "E", 822274),
    "GES_SCALAR_C_H": ("LatentGate-Scalar", "C", "H", 822274),
    "GES_SCALAR_E_H": ("LatentGate-Scalar", "E", "H", 887810),
    "GES_SCALAR_H_E": ("LatentGate-Scalar", "H", "E", 887810),
}
_MODULES = None


def originals():
    global _MODULES
    if _MODULES is not None:
        return _MODULES
    locked()
    for directory in (THREE / "scripts", DIRECTIONAL / "scripts"):
        sys.path.insert(0, str(directory))
    import shared
    import infrastructure

    for module, expected in ((shared, THREE / "scripts/shared.py"),
                             (infrastructure, DIRECTIONAL / "scripts/infrastructure.py")):
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError(f"Historical import collision: {module.__file__} != {expected}")
    modules = []
    for name, path in (("_original_gates_three", THREE / "scripts/models.py"),
                       ("_original_gates_directional", DIRECTIONAL / "scripts/directional.py")):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    _MODULES = tuple(modules)
    return _MODULES


def make_model(name: str, seed: int = 42):
    if name not in SPECS:
        raise ValueError(f"Not an original architecture: {name}")
    flat, pair = originals()
    locked()["p4"].set_seed(seed)
    return pair.make_model(name) if name.startswith("GES_") else flat.make_model(name)


def model_rows():
    rows = []
    for name, (family, target, source, count) in SPECS.items():
        base = DIRECTIONAL if family == "LatentGate-Scalar" else THREE
        path = base / ("scripts/directional.py" if family == "LatentGate-Scalar" else "scripts/models.py")
        rows.append({
            "model": name, "family": family, "target_or_core": target, "source_or_correction": source,
            "source": str(path.relative_to(REPO)),
            "symbol": "DirectionalGatedES" if family == "LatentGate-Scalar" else "ScalarFusion",
            "architecture_version": "original_gates_v1",
            "trainable_parameters": count, "input_order": target + source,
            "trainer": "phase4a_common.train_pair" if family == "LatentGate-Scalar" else "phase4a_common.train_flat",
        })
    return rows


def historical_run(name: str, seed: int) -> Path:
    base = DIRECTIONAL / "runs" if name.startswith("GES_") else THREE / "phase1"
    return base / f"{name}_seed{seed}"


def predict(model, name, arrays, rows, device):
    p4 = locked()["p4"]
    if name.startswith("GES_"):
        _, target, source, _ = SPECS[name]
        return p4.predict_pair(model, arrays[target][rows], arrays[source][rows], device).astype("float64")
    import numpy as np

    x = np.concatenate([arrays[k][rows] for k in DIMS], axis=1)
    return p4.predict_flat(model, x, device).astype("float64")
