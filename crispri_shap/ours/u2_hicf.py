"""Step u2: HiCFoundation TSS tokens for one cell at the v3 loci.  usage: python u2_hicf.py GM12878

5 kb resolution, 240-bin window
centred on the TSS bin, Task-6 encoder grid, central row + centre patch. Only the gene list changes --
it is the v3 cohort (author TSS), so the loci differ from the old-TSS three_cell run and cannot be
reused from it (67% overlap, but the per-chromosome sparse cache dominates the cost, so a partial
reuse would save little and risks mixing two locus sets).

K562 is NOT rebuilt here: extraction_work/k562_v3/features/hicf_loci.npz is the same Hi-C file at the
same loci. u4_store.py reads it directly.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import CELLS, GENES, HIC, feat_dir
from extraction.bootstrap import ensure_sys_path

ensure_sys_path()
from ge_hic_pred.hicfoundation.checkpoint import DEFAULT_CHECKPOINT  # noqa: E402
from ge_hic_pred.hicfoundation.dataset import make_chromosome_dataloader  # noqa: E402
from ge_hic_pred.hicfoundation.extract import forward_batch  # noqa: E402
from ge_hic_pred.hicfoundation.inference import load_pretrained_model  # noqa: E402
from ge_hic_pred.hicfoundation.preprocess import compute_genome_total_count  # noqa: E402
from ge_hic_pred.hicfoundation.sparse_cache import ChromosomeSparseCache  # noqa: E402

WINDOW = 240
GRID = WINDOW // 16


def main() -> None:
    cell = sys.argv[1]
    if cell not in CELLS:
        raise SystemExit(f"cell must be one of {CELLS}")
    feat = feat_dir(cell)
    hic = HIC[cell]
    out = feat / "hicf_loci.npz"
    if out.is_file():
        print(f"{out} exists; nothing to do")
        return

    genes = pd.read_parquet(GENES)
    loci = genes.drop_duplicates("locus_id")[["locus_id", "chrom", "bin5"]].rename(columns={"chrom": "chr"})
    loci = loci.reset_index(drop=True)
    print(f"{cell}: {len(loci)} loci from {GENES}", flush=True)

    tc_path = feat / "hic_total_count.json"
    if tc_path.is_file():
        total = json.loads(tc_path.read_text())["total_count"]
        print(f"total_count={total:.4g} (cached)", flush=True)
    else:
        t0 = time.time()
        total = compute_genome_total_count(hic)
        tc_path.write_text(json.dumps({"hic": str(hic), "total_count": total}) + "\n")
        print(f"total_count={total:.4g} ({time.time() - t0:.0f}s)", flush=True)

    device = torch.device("cuda")
    model = load_pretrained_model(DEFAULT_CHECKPOINT, window_bins=WINDOW, device=device)
    print(f"checkpoint {DEFAULT_CHECKPOINT}", flush=True)

    rows, centers, ids, status = [], [], [], []
    for chrom in loci["chr"].unique():
        sub = loci[loci["chr"] == chrom].sort_values("bin5").reset_index(drop=True)
        t0 = time.time()
        cache = ChromosomeSparseCache.from_hic(hic, chroms=[chrom])
        dl = make_chromosome_dataloader(sub, cache, chrom, WINDOW, batch_size=16)
        n = 0
        for batch in dl:
            for r in forward_batch(model, batch, total, device, use_bf16=True, grid_tokens=GRID):
                ids.append(r["locus_id"])
                rows.append(r["central_row"].numpy())
                centers.append(r["central_patch"].numpy())
                status.append(r["bounds"].get("embedding_status", "encoded"))
                n += 1
        del cache
        print(f"{chrom}: {n} loci in {time.time() - t0:.0f}s", flush=True)

    H_row = np.stack(rows).astype(np.float16)
    H_center = np.stack(centers).astype(np.float32)
    status = np.asarray(status)
    assert np.allclose(H_row[status == "encoded", GRID // 2].astype(np.float32),
                       H_center[status == "encoded"], atol=1e-2)
    np.savez(out, locus_id=np.asarray(ids), H_row=H_row, H_center=H_center, status=status)
    print(f"saved {len(ids)} loci; encoded={(status == 'encoded').sum()} empty={(status != 'encoded').sum()}")


if __name__ == "__main__":
    main()
