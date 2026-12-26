"""Step u4: assemble the 3-cell feature store (GM12878, K562, IMR90) in the ge_gates layout.

One row per (gene, cell), rows ordered GM12878 then K562 then IMR90.

  C (base)  ChromBERT region embedding, reused from k562_v3 -- cell-independent by design, so the
            same vector is written for all three cells.
  H         HiCFoundation TSS tokens from each cell's own Hi-C (u2; K562 reused from k562_v3).
  E         zeros placeholder; training replaces it with the es_E overlay (u5c).
  y         log2(mean TPM + 1) from each cell's own ENCODE RNA-seq.

A gene is kept only if it is usable in ALL THREE cells (Hi-C encoded and the 250 kb epi window inside
the chromosome), so the cells share one gene set. That can drop a few genes the K562-only v3 store
kept; the count is printed and the K562 CRISPRi pair set is intersected downstream, as everywhere else
in this comparison.

CHECK: the K562 labels and base C must match the k562_v3 store exactly for the genes both keep.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import CELLS, FEAT, GENES, RNA, STORE, V3
from ge_gates.data.config import sha256_file


def cell_labels(genes: pd.DataFrame, cell: str) -> np.ndarray:
    """log2(mean TPM + 1) per gene."""
    rna = pd.read_csv(RNA[cell], sep="\t")
    rna = rna[rna.gene_id.str.startswith("ENSG")].copy()
    rna["gid"] = rna.gene_id.str.split(".").str[0]
    tpm = rna.groupby("gid")["TPM"].mean()
    missing = ~genes.gene_id.isin(tpm.index)
    if missing.any():
        raise SystemExit(f"{cell}: {int(missing.sum())} cohort genes absent from {RNA[cell]}")
    return tpm.loc[genes.gene_id].to_numpy(np.float64)


def main() -> None:
    genes = pd.read_parquet(GENES)
    cb = np.load(V3 / "features" / "chrombert_regions.npz")
    c_pos = pd.Series(np.arange(len(cb["build_region_index"])), index=cb["build_region_index"])
    ci = c_pos.loc[genes["build_region_index"]].to_numpy()

    # Per-cell Hi-C and epi. K562 comes from the v3 build; the other two from u2/u3.
    hz, ez, hi, src = {}, {}, {}, {}
    for c in CELLS:
        if c == "K562":                       # same Hi-C file, same bigWigs, same loci as k562_v3
            h_path, e_path = V3 / "features" / "hicf_loci.npz", V3 / "features" / "mixhic_genes.npz"
        else:
            h_path, e_path = FEAT / c / "hicf_loci.npz", FEAT / c / "epi_genes.npz"
        src[c] = {"hicf": str(h_path), "epi": str(e_path)}
        hz[c] = np.load(h_path)
        ez[c] = np.load(e_path, allow_pickle=True)
        assert (ez[c]["gene_id"].astype(str) == genes["gene_id"].to_numpy(str)).all(), f"{c}: gene order"
        h_pos = pd.Series(np.arange(len(hz[c]["locus_id"])), index=hz[c]["locus_id"].astype(str))
        hi[c] = h_pos.loc[genes["locus_id"]].to_numpy()

    keep = np.ones(len(genes), bool)
    for c in CELLS:
        ok_h = hz[c]["status"][hi[c]].astype(str) == "encoded"
        ok_e = ez[c]["valid"]
        print(f"{c}: hic_empty={int((~ok_h).sum())} epi_edge={int((~ok_e).sum())}")
        keep &= ok_h & ok_e
    print(f"genes={len(genes)} kept in all three cells={int(keep.sum())} "
          f"(v3 K562-only store kept {len(genes)})")
    g = genes[keep].reset_index(drop=True)
    ci_k = ci[keep]

    N = int(keep.sum())
    C_block = cb["C"][ci_k].astype(np.float32)
    blocks, metas = [], []
    for c in CELLS:
        tpm = cell_labels(g, c)
        y = np.log2(tpm + 1.0)
        blocks.append({"C": C_block,
                       "H_row": hz[c]["H_row"][hi[c][keep]].astype(np.float16),
                       "H_center": hz[c]["H_center"][hi[c][keep]].astype(np.float32),
                       "E": ez[c]["E"][keep].astype(np.float32)})
        metas.append(pd.DataFrame({
            "species": "human", "gene_id": g["gene_id"].astype(str),
            "gene_symbol": g["gene_name"].fillna("").astype(str),
            "chromosome": g["chrom"].astype(str), "tss": g["tss"].astype(np.int64),
            "biosample": c, "sample_id": g["gene_id"].astype(str) + "|" + c,
            "locus_id": g["locus_id"].astype(str),
            "mean_TPM": tpm, "y": y,
            "cb_gene_index": g["build_region_index"].astype(np.int64),
            "ortholog_id": pd.Series([None] * N, dtype="object")}))

    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "row", np.arange(len(meta), dtype=np.int64))
    meta["e3a_row_index"] = np.arange(len(meta), dtype=np.int64)
    arrays = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    for k, a in arrays.items():
        assert np.isfinite(a.astype(np.float32)).all(), k
        assert len(a) == len(meta), k

    # The K562 rows must reproduce the v3 store for the genes both keep.
    v3m = pd.read_parquet(V3 / "feature_store" / "human" / "meta.parquet")
    k = meta[meta.biosample == "K562"].reset_index(drop=True)
    k = k.assign(pos=np.arange(len(k)))                      # position within the K562 block
    j = k.merge(v3m[["gene_id", "y", "row"]].rename(columns={"y": "y_v3", "row": "row_v3"}),
                on="gene_id", how="inner", validate="one_to_one")
    dy = float(np.abs(j.y - j.y_v3).max())
    v3C = np.load(V3 / "feature_store" / "human" / "C.npy", mmap_mode="r")
    # C is written identically for all three cells, so the K562 block's C is C_block[pos].
    dC = float(np.abs(C_block[j.pos.to_numpy()] - v3C[j.row_v3.to_numpy()]).max())
    print(f"K562 vs v3 store: {len(j)} shared genes, max |dy|={dy:.3e}, max |dC|={dC:.3e}")
    assert dy < 1e-9 and dC < 1e-6, "K562 rows do not reproduce the v3 store"

    out = STORE / "human"
    out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out / "meta.parquet", index=False)
    manifest = {"species": "human", "panel": CELLS, "n_rows": len(meta), "arrays": {},
                "audit": {"all_pass": True,
                          "note": "3-cell store on the author's TSS, built by crispri_shap/ours/u4_store.py; "
                                  "base C reused from k562_v3 (cell-independent)"},
                "sources": src,
                "built_utc": datetime.now(timezone.utc).isoformat()}
    manifest["arrays"]["meta.parquet"] = {"sha256": sha256_file(out / "meta.parquet")}
    for k_, a in arrays.items():
        np.save(out / f"{k_}.npy", a)
        manifest["arrays"][f"{k_}.npy"] = {"shape": list(a.shape), "dtype": str(a.dtype),
                                           "sha256": sha256_file(out / f"{k_}.npy")}
        print(f"saved {k_} {a.shape} {a.dtype}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(meta.groupby("biosample").size().to_dict())
    print(meta.groupby("biosample").y.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
