"""Step u3: ATAC/DNase window validity + means for one cell.  usage: python u3_epi.py GM12878

The base E written here is a ZERO PLACEHOLDER. E01_human_chrom_rebuilt/all
is listed in configs/feature_maps/three_cell_fold_feature_map.yaml, so ge_gates.data.overlays
.apply_fold_overlays replaces E wholesale with the es_E overlay (and C with access_C) at training time,
and raises FileNotFoundError if the overlay is missing. The real E arrives in u5c.

What this step genuinely produces is `valid` -- whether the gene's 250 kb window lies inside the
chromosome -- which together with Hi-C status decides membership of the store.

K562 is NOT rebuilt: extraction_work/k562_v3/features/mixhic_genes.npz covers the same genes from the
same bigWigs. u4_store.py reads it directly.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from common import CELLS, GENES, TRACKS, feat_dir
from epi3 import raw_arms

E_DIM = 1024


def main() -> None:
    cell = sys.argv[1]
    if cell not in CELLS:
        raise SystemExit(f"cell must be one of {CELLS}")
    feat = feat_dir(cell)
    out = feat / "epi_genes.npz"
    if out.is_file():
        print(f"{out} exists; nothing to do")
        return

    atac, dnase = TRACKS[cell]
    for p in (atac, dnase):
        if not p.is_file():
            raise SystemExit(f"missing track {p}")
    genes = pd.read_parquet(GENES)
    t0 = time.time()
    arms, valid = raw_arms(genes, atac, dnase)
    print(f"{cell}: epi windows built, valid={int(valid.sum())}/{len(genes)} ({time.time() - t0:.0f}s)",
          flush=True)
    assert np.isfinite(arms).all()

    E = np.zeros((len(genes), E_DIM), dtype=np.float32)   # placeholder; replaced by the es_E overlay
    np.savez(out, gene_id=genes["gene_id"].to_numpy(), E=E, valid=valid,
             atac_mean=arms[..., 0].mean(1), dnase_mean=arms[..., 1].mean(1),
             e_is_placeholder=np.array(True))
    print(f"{cell}: atac_mean>0 for {(arms[..., 0].mean(1) > 0).sum()} genes, "
          f"dnase_mean>0 for {(arms[..., 1].mean(1) > 0).sum()} genes")


if __name__ == "__main__":
    main()
