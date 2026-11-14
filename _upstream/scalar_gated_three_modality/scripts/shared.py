"""Read-only imports of the validated train14 infrastructure."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
P3E = REPO / "experiments/phase3e_centered_dual_state"
sys.path.insert(0, str(P3E / "scripts"))
import p3e_paths as sources
import common as f1c
import phase4a_common as locked
import metrics_lib as metrics

CONFIG = json.loads((ROOT / "config.json").read_text())
TRAIN_CFG = dict(locked.TRAIN_CFG)
MODELS = tuple(CONFIG["architectures"] + CONFIG["controls"])


def require(condition, message):
    if not condition:
        raise RuntimeError(message)
