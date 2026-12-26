"""Step v1: CRISPRi pairs Puget can score, and the list of sequence-embedding jobs for each Puget version.

Pairs: EPCrisprBenchmark K562 (same file as the gate-model test), gene in Puget's gene table (any split; Puget never
saw K562, so every K562 prediction is for an unseen cell type), element fully inside the gene's window (524,288 bp for
Puget-AlphaGenome, 196,608 bp for Puget-Enformer), and Puget's TSS within 5 kb of the benchmark's TSS (same filter as
the gate-model test).
Jobs: one unmasked window per gene (CRISPRi genes + Puget's K562 test genes, used for the normal-run check and SHAP),
plus one window per pair with the element's bases blanked. Element bins (1,024 bp) are stored in model orientation
(minus-strand windows are reversed by Puget, in both sequence and Hi-C).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("PUGET_WORK", Path.home() / "puget_validation"))
# The Puget workspace: holds the Noble-Lab clone as Puget/, its conda envs as envs/, and
# results/. It is NOT in this repo -- see crispri_shap/puget/README.md. Override with PUGET_WORK.
P = ROOT / "Puget" / "outputs"
OUT = ROOT / "results"
CRISPR = Path(os.environ.get(                      # the same table our side scores, see ours/common.py
    "GE_CRISPR_TSV",
    Path(__file__).resolve().parents[1] / "data"
    / "EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv"))
MODELS = {"alphagenome": ("borzoi_data/Borzoi_gene_manifest.csv", 524288, 512),
          "enformer": ("enformer_data/Enformer_gene_manifest.csv", 196608, 192)}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    C = pd.read_csv(CRISPR, sep="\t")
    assert set(C.CellType) == {"K562"}
    for name, (man, L, nb) in MODELS.items():
        M = pd.read_csv(P / man)
        M = M[M.split.isin(["train", "valid", "test"])].copy()
        assert (M.gene_window_end - M.gene_window_start == L).all()
        x = C.merge(M[["gene_id", "gene_name", "chrom", "TSS", "strand", "split", "gene_window_start"]],
                    left_on="measuredGeneEnsemblId", right_on="gene_id", suffixes=("", "_g"))
        w = x.gene_window_start
        x = x[(x.chromStart >= w) & (x.chromEnd <= w + L) & ((x.TSS - x.startTSS).abs() <= 5000)].copy()
        x = x.drop_duplicates(["name", "gene_id"]).reset_index(drop=True)
        b0 = (x.chromStart - x.gene_window_start) // 1024
        b1 = -((x.gene_window_start - x.chromEnd) // 1024)                 # ceil
        minus = x.strand == "-"
        x["bin0"] = np.where(minus, nb - b1, b0)
        x["bin1"] = np.where(minus, nb - b0, b1)
        mid = (x.chromStart + x.chromEnd) // 2
        x["dist"] = (mid - x.TSS).abs()
        genes = pd.concat([M[M.gene_id.isin(x.gene_id)], M[M.split == "test"]]).drop_duplicates("gene_id")
        base = pd.DataFrame({"kind": "base", "gene_id": genes.gene_id.values, "gene": genes.gene_name.values,
                             "chrom": genes.chrom.values, "start": genes.gene_window_start.values,
                             "end": genes.gene_window_start.values + L, "strand": genes.strand.values,
                             "split": genes.split.values, "mask_start": -1, "mask_end": -1, "pair": -1})
        masked = pd.DataFrame({"kind": "masked", "gene_id": x.gene_id, "gene": x.gene_name, "chrom": x.chrom,
                               "start": x.gene_window_start, "end": x.gene_window_start + L, "strand": x.strand,
                               "split": x.split, "mask_start": x.chromStart, "mask_end": x.chromEnd, "pair": x.index})
        J = pd.concat([base, masked], ignore_index=True)
        J["start"], J["end"] = J.start.astype(np.int64), J.end.astype(np.int64)
        J.to_csv(OUT / f"jobs_{name}.tsv", sep="\t", index=False)
        bj = {g: i for i, g in enumerate(base.gene_id)}
        x["base_job"] = x.gene_id.map(bj)
        x["masked_job"] = len(base) + np.arange(len(x))
        x.to_csv(OUT / f"pairs_{name}.tsv", sep="\t", index=False)
        print(f"{name}: {len(x)} pairs ({int(x.Regulated.sum())} hits) on {x.gene_id.nunique()} genes; "
              f"jobs {len(J)} = {len(base)} gene windows + {len(masked)} blanked; "
              f"median element {int((x.chromEnd - x.chromStart).median())} bp -> median {int((x.bin1 - x.bin0).median())} bins")


if __name__ == "__main__":
    main()
