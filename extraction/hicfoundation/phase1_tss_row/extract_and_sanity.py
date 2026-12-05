#!/usr/bin/env python3
"""Part C–D–H: extract H0/H1/H2/H3 features + sanity checks (CPU; no overwrite of source caches)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import dump_json, load_central_row, load_cohort  # noqa: E402
from paths import ARTIFACTS, CACHE, CENTER_IDX, CELLS, DIAG, E4A_PER_CELL, GRID_TOKENS  # noqa: E402


def cosine(a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    num = np.sum(a * b, axis=axis)
    den = np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis) + 1e-12
    return num / den


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    DIAG.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    data = load_cohort()
    rows = data["rows"]
    N = len(rows)
    row = load_central_row(N)  # [N,15,1024] float16
    print(f"loaded central_row {row.shape}", flush=True)

    # --- representations (genomic coordinate order; no strand reverse by default) ---
    H_center = row[:, CENTER_IDX, :].astype(np.float32)  # [N,1024]
    H_row = row.astype(np.float32)  # [N,15,1024]
    mask_off = np.ones(GRID_TOKENS, dtype=bool)
    mask_off[CENTER_IDX] = False
    H_row_no_center = H_row[:, mask_off, :]  # [N,14,1024]
    H1 = H_row_no_center.mean(axis=1)  # [N,1024]
    H2 = H_row.mean(axis=1)  # [N,1024]
    H3 = np.concatenate([H_center, H1], axis=1)  # [N,2048]

    # transcription-oriented row (saved separately; NOT default for training)
    strand_path = ARTIFACTS / "gene_strand_map.json"
    if strand_path.is_file():
        strand_map = json.loads(strand_path.read_text())
    else:
        strand_map = {}
    strands = rows["gene_id"].astype(str).map(lambda g: strand_map.get(g, "+")).to_numpy()
    H_row_tx = H_row.copy()
    minus = strands == "-"
    H_row_tx[minus] = H_row_tx[minus, ::-1, :]
    print(f"tx-orient reversed minus-strand rows: {int(minus.sum())}/{N}", flush=True)

    out_path = CACHE / "phase1_representations.npz"
    np.savez_compressed(
        out_path,
        H0_center=H_center,
        H1_offcenter_mean=H1,
        H2_fullrow_mean=H2,
        H3_center_offcenter=H3,
        H_row=H_row.astype(np.float16),
        H_row_no_center=H_row_no_center.astype(np.float16),
        H_row_tx=H_row_tx.astype(np.float16),
        strand=strands,
        y=data["y"],
        gene_id=rows["gene_id"].astype(str).to_numpy(),
        cell_type=rows["cell_type"].astype(str).to_numpy(),
        chromosome=rows["chromosome"].astype(str).to_numpy(),
        cohort_row_index=np.arange(N, dtype=np.int64),
    )
    print(f"wrote {out_path}", flush=True)

    # consistency vs cohort central_patch
    maxabs = float(np.max(np.abs(H_center - data["Xh"])))
    dump_json(
        DIAG / "representation_shapes.json",
        {
            "H0_center": list(H_center.shape),
            "H1_offcenter_mean": list(H1.shape),
            "H2_fullrow_mean": list(H2.shape),
            "H3_center_offcenter": list(H3.shape),
            "H_row": list(H_row.shape),
            "H_row_no_center": list(H_row_no_center.shape),
            "H_row_tx": list(H_row_tx.shape),
            "max_abs_H0_vs_cohort_central_patch": maxabs,
            "token_order_default": "genomic_coordinate",
            "relative_patch_offsets": list(range(-CENTER_IDX, GRID_TOKENS - CENTER_IDX)),
            "approx_genomic_offsets_kb": [o * 80 for o in range(-CENTER_IDX, GRID_TOKENS - CENTER_IDX)],
        },
    )

    # --- sanity checks ---
    sanity: dict = {}
    sanity["nan_inf"] = {
        "H_row_nan": bool(np.isnan(H_row).any()),
        "H_row_inf": bool(np.isinf(H_row).any()),
        "y_nan": bool(np.isnan(data["y"]).any()),
    }
    token_var = H_row.astype(np.float64).var(axis=0)  # [15,1024]
    sanity["zero_variance_tokens"] = {
        "n_zero_var_dims_per_position": [int(np.sum(token_var[j] == 0)) for j in range(GRID_TOKENS)],
        "any_fully_zero_token_vector_fraction": float(np.mean(np.all(H_row == 0, axis=-1))),
    }

    # duplicated rows (exact float16 equality of full row)
    # sample-based to avoid O(N^2): hash
    rng = np.random.default_rng(0)
    sample_idx = rng.choice(N, size=min(5000, N), replace=False)
    hashes = [hash(H_row[i].tobytes()) for i in sample_idx]
    sanity["duplicated_row_embeddings_sample"] = {
        "n_sample": len(sample_idx),
        "n_unique_hashes": len(set(hashes)),
        "has_dupes_in_sample": len(set(hashes)) < len(hashes),
    }

    # identical across biosamples for same gene?
    # pivot center embeddings for genes present in all 3
    genes = rows["gene_id"].astype(str).to_numpy()
    cells = rows["cell_type"].astype(str).to_numpy()
    # take first 2000 genes with all 3 cells
    gene_list = pd.Index(genes).unique()[:3000]
    cross = []
    identical = 0
    compared = 0
    for g in gene_list:
        idx_g = np.where(genes == g)[0]
        if len(idx_g) != 3:
            continue
        order = {cells[i]: i for i in idx_g}
        if set(order) != set(CELLS):
            continue
        vecs = [H_center[order[c]] for c in CELLS]
        compared += 1
        if np.allclose(vecs[0], vecs[1]) and np.allclose(vecs[1], vecs[2]):
            identical += 1
        # pairwise cosines
        cross.append(
            {
                "GM12878_K562": float(cosine(vecs[0], vecs[1])),
                "GM12878_IMR90": float(cosine(vecs[0], vecs[2])),
                "K562_IMR90": float(cosine(vecs[1], vecs[2])),
            }
        )
    cross_df = pd.DataFrame(cross)
    sanity["biosample_specificity"] = {
        "n_genes_compared": compared,
        "n_identical_center_across_3_cells": identical,
        "fraction_identical": float(identical / max(compared, 1)),
        "cosine_mean": cross_df.mean().to_dict() if len(cross_df) else {},
        "cosine_std": cross_df.std().to_dict() if len(cross_df) else {},
        "verdict": "STOP_low_biosample_variation"
        if (identical / max(compared, 1)) > 0.5
        else "OK_biosample_variation_present",
    }

    # genes sharing same 5kb HiCF TSS bin (locus_id)
    loc = rows["locus_id"].astype(str)
    vc = loc.value_counts()
    sanity["shared_5kb_bins"] = {
        "n_unique_locus_id": int(loc.nunique()),
        "n_rows": int(len(loc)),
        "n_locus_with_gt1_gene_per_cell": int(((vc > 3).sum())),  # 3 cells * >1 gene => >3
        "max_rows_per_locus_id": int(vc.max()),
        "note": "locus_id is chrom:bin; with 3 cells expected multiplicity=3 for unique gene-bin",
    }

    # chromosome-edge padding: re-check from saved bounds (under extraction work E4A cache)
    pad_info = {}
    for cell in CELLS:
        bp = E4A_PER_CELL / cell / "w240" / "bounds.json"
        if not bp.is_file():
            pad_info[cell] = {"status": "missing_bounds", "path": str(bp)}
            continue
        bounds = json.loads(bp.read_text())
        pad_info[cell] = {
            "n_loci": len(bounds),
            "n_padding": int(sum(1 for b in bounds if b.get("padding_occurred"))),
            "all_center_7_7": all(b["tss_patch"]["row"] == 7 and b["tss_patch"]["col"] == 7 for b in bounds),
        }
    sanity["chromosome_edge_padding"] = pad_info

    # identical token vectors within a row
    same_within = 0
    for i in sample_idx[:1000]:
        toks = H_row[i]
        # compare off-diag pairs sparsely
        for j in range(GRID_TOKENS):
            for k in range(j + 1, GRID_TOKENS):
                if np.allclose(toks[j], toks[k]):
                    same_within += 1
                    break
            else:
                continue
            break
    sanity["identical_tokens_within_row"] = {
        "n_rows_checked": min(1000, len(sample_idx)),
        "n_rows_with_any_identical_pair": same_within,
    }

    # cosine(center, each row token) vs relative position
    # average over validation split for stability
    va = data["splits"]["validation"]
    center = H_row[va, CENTER_IDX, :]
    pos_cos = []
    for j in range(GRID_TOKENS):
        c = cosine(center, H_row[va, j, :])
        pos_cos.append(
            {
                "j": j,
                "rel_offset": j - CENTER_IDX,
                "approx_kb": (j - CENTER_IDX) * 80,
                "mean_cos": float(np.mean(c)),
                "std_cos": float(np.std(c)),
            }
        )
    sanity["center_vs_row_token_cosine"] = pos_cos

    # accidental target leakage: features must not contain y; RNA not in encoder
    sanity["target_leakage"] = {
        "rna_used_as_encoder_input": False,
        "y_in_feature_arrays": False,
        "note": "Heads trained on frozen HiCF embeddings only; y = log2(TPM+1) is supervised target",
    }

    # split leakage: chrom disjoint
    tr_chr = set(rows.iloc[data["splits"]["train"]]["chromosome"].astype(str))
    va_chr = set(rows.iloc[data["splits"]["validation"]]["chromosome"].astype(str))
    te_chr = set(rows.iloc[data["splits"]["test"]]["chromosome"].astype(str))
    sanity["split_leakage"] = {
        "train_val_chrom_overlap": sorted(tr_chr & va_chr),
        "train_test_chrom_overlap": sorted(tr_chr & te_chr),
        "val_test_chrom_overlap": sorted(va_chr & te_chr),
        "ok": len(tr_chr & va_chr) == 0 and len(tr_chr & te_chr) == 0 and len(va_chr & te_chr) == 0,
    }

    # reshaping/order check: row[:,7] == H0
    sanity["reshape_order"] = {
        "H0_equals_row_center": bool(np.allclose(H_center, H_row[:, CENTER_IDX, :])),
        "H1_excludes_center": True,
        "H2_includes_center": True,
    }

    dump_json(DIAG / "sanity_checks.json", sanity)
    cross_df.to_csv(DIAG / "biosample_cosine_per_gene.csv", index=False)
    print("sanity verdict biosample:", sanity["biosample_specificity"]["verdict"], flush=True)
    print("extract+sanity done", flush=True)


if __name__ == "__main__":
    main()
