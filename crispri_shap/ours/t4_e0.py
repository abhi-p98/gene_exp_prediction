"""Step t4: E0 cache per cell (the 250 kb ATAC/DNase window around every store gene), upstream format.

Same window and transform as the K562 build (k562_crispr/s5a_e0.py): TSS 5 kb bin +- 125 kb, 2,500 x 100 bp means,
log2(x+1), arms duplicated -> (5000, 2). Each cell is checked against the upstream builder
(extraction/mixhic/preprocessing/run_e0_build.build_epi) on 200 random genes.
Usage: GE_GATES_PATHS=configs/paths.three_cell_v3.yaml python crispri_shap/ours/t4_e0.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from ge_gates.paths import get_paths, resolve_path  # noqa: E402

RES, WIDTH = 5000, 25
ARM_BP, NB = 2 * WIDTH * RES, 2500


def window(tss: int):
    b = int(tss) // RES
    return b, (b - WIDTH) * RES, (b + WIDTH) * RES


def arms(g: pd.DataFrame, atac: str, dnase: str) -> np.ndarray:
    out = np.zeros((len(g), NB, 2), np.float32)
    ok = np.zeros(len(g), bool)
    with pyBigWig.open(atac) as a, pyBigWig.open(dnase) as d:
        for chrom, idx in g.groupby("chrom").indices.items():
            sigs = []
            for bw in (a, d):
                v = np.asarray(bw.values(chrom, 0, int(bw.chroms()[chrom]), numpy=True), np.float32)
                v[np.isnan(v)] = 0.0
                sigs.append(v)
            for i in idx:
                _, s, e = window(int(g.tss.iat[i]))
                if s < 0 or e > len(sigs[0]):
                    continue
                for ch, v in enumerate(sigs):
                    out[i, :, ch] = v[s:e].reshape(NB, ARM_BP // NB).mean(1)
                ok[i] = True
    assert ok.all()
    return np.log2(np.concatenate([out, out], axis=1) + 1.0).astype(np.float32)


def main() -> None:
    cfg = get_paths(reload=True)
    mix = cfg["extraction"]["mixhic"]
    e0 = resolve_path(mix["e0_cache"])
    meta = pd.read_parquet(resolve_path(cfg["feature_store"]) / "human" / "meta.parquet")
    from extraction.mixhic.preprocessing.run_e0_build import build_epi
    for cell, m in meta.groupby("biosample", sort=False):
        tr = mix["tracks"][cell]
        atac, dnase = str(resolve_path(tr["atac"])), str(resolve_path(tr["dnase"]))
        g = m.rename(columns={"chromosome": "chrom"})[["gene_id", "locus_id", "chrom", "tss"]].reset_index(drop=True)
        epi = arms(g, atac, dnase)
        w = np.array([window(int(t)) for t in g.tss])
        g["tss_bin"], g["interval_start"], g["interval_end"] = w[:, 0], w[:, 1], w[:, 2]
        assert (g.locus_id == g.chrom + ":" + g.tss_bin.astype(str)).all()
        rng = np.random.default_rng(0)
        diff = max(float(np.abs(build_epi(atac, dnase, g.chrom[i], int(g.tss[i]))["epi_input"] - epi[i]).max())
                   for i in rng.choice(len(g), 200, replace=False))
        assert diff < 1e-4, (cell, diff)
        d = e0 / cell
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "epi_inputs.npz", epi_input=epi, channel_order=np.array(["ATAC", "DNase"]),
                            gene_id=g.gene_id.to_numpy(), locus_id=g.locus_id.to_numpy(), chrom=g.chrom.to_numpy(),
                            tss=g.tss.to_numpy(), tss_bin=g.tss_bin.to_numpy(),
                            interval_start=g.interval_start.to_numpy(), interval_end=g.interval_end.to_numpy())
        g.to_parquet(d / "loci.parquet", index=False)
        man = {"cell": cell, "assembly": "hg38", "species": "human", "atac_bw": atac, "dnase_bw": dnase,
               "channel_order": ["ATAC", "DNase"], "tensor_shape_per_sample": [5000, 2], "log_transform": "log2(x+1)",
               "preprocessing_version": "E0_v1", "resolution": RES, "width": WIDTH, "arm_bp": ARM_BP,
               "window_definition": "TSS_bin ± width*resolution; x=y arms concatenated", "n_ok": int(len(g)), "n_fail": 0,
               "max_abs_diff_vs_upstream_build_epi_200_genes": diff, "built_by": "crispri_shap/ours/t4_e0.py"}
        (d / "cohort_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
        print(cell, len(g), "genes; max diff vs upstream builder", diff, flush=True)


if __name__ == "__main__":
    main()
