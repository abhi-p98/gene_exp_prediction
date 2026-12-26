"""Step t5: E-S encoder for the 3-cell panel with the unmodified upstream recipe (encoder human_all3_trainChrom:
GM12878 + K562 + IMR90, train chromosomes to train, chr4 to pick the epoch), then the es_E overlay.
Usage: GE_GATES_PATHS=configs/paths.three_cell_v3.yaml python crispri_shap/ours/t5_es.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import _shim  # noqa: E402,F401  (torch._six for timm 0.3.2)


def main() -> None:
    from ge_gates.paths import get_paths
    get_paths(reload=True)
    from extraction.mixhic.pretrain import pairing
    from extraction.mixhic.pretrain.train_all_encoders import train_one
    print(json.dumps(pairing.E_PRETRAIN_CONFIGS["human_all3_trainChrom"], indent=1), flush=True)
    print(json.dumps(train_one("human_all3_trainChrom", force=False), indent=2), flush=True)
    from extraction.mixhic import extract_es_embeddings
    extract_es_embeddings.main(["--encoder-id", "human_all3_trainChrom", "--species", "human", "--force"])


if __name__ == "__main__":
    main()
