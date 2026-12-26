"""Join our CRISPRi predictions with Puget's into the one table the figure scripts read.

Our pipeline and Puget's score overlapping but not identical sets of element-gene pairs. Each
drops a pair for its own reasons: the gene must be in that pipeline's feature store or gene
table, the element must fall inside that pipeline's input window, and that pipeline's TSS must
agree with the benchmark's to within 5 kb. This script keeps the pairs BOTH scored, so every
figure compares the two methods on the same rows.

Inputs
    ours    outputs/three_cell_v3/perturbation_pairs_seedmean.tsv   (crispri_shap/ours/u8_crispri.py)
    theirs  <PUGET_WORK>/results/crispri_enformer.tsv               (crispri_shap/puget/v4_predict.py)

Output
    crispri_shap/compare/pairs_shared.tsv

Usage
    python crispri_shap/compare/build_pairs.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OURS = Path(os.environ.get("GE_OUTPUTS", ROOT / "outputs")) / "three_cell_v3"
PUGET = Path(os.environ.get("PUGET_WORK", Path.home() / "puget_validation")) / "results"
OUT = HERE / "pairs_shared.tsv"

KEYS = ["name", "measuredGeneSymbol", "Regulated"]
MODELS = ("GES_SCALAR_C_E", "SG_CE_H", "SG_HE_C")   # FuseXP_CM, FuseXP_CM^H, FuseXP_HM^C

# Puget offers three choices of what to delete from its input, not three models. We use `seq`:
# it blanks the element's DNA and leaves the contact map alone, which is the operation that
# matches ours. `hic` and `both` also cut the element's contacts, which real CRISPRi does not do
# -- dCas9-KRAB closes chromatin, it does not refold the locus. They are carried for reference.
PVAR = ("seq", "hic", "both")


def frac_change(base: np.ndarray, pert: np.ndarray) -> np.ndarray:
    """Fractional change in linear TPM, the definition our pipeline uses (ours/u8_crispri.py).

    The models predict y = log2(1 + TPM), so a difference in y is not a fractional change. This
    undoes the transform on both sides before taking the ratio.
    """
    return np.clip(2.0 ** pert - 1, 0, None) / np.clip(2.0 ** base - 1, 1e-6, None) - 1


def main() -> None:
    f_ours, f_puget = OURS / "perturbation_pairs_seedmean.tsv", PUGET / "crispri_enformer.tsv"
    for f in (f_ours, f_puget):
        if not f.exists():
            raise SystemExit(f"missing {f}\nSee crispri_shap/README.md for which step writes it.")

    # --- our side: one row per (pair, model), mean over the 20 seeds -> one column per model
    A = pd.read_csv(f_ours, sep="\t")
    missing = set(MODELS) - set(A.model.unique())
    if missing:
        raise SystemExit(f"our table is missing {sorted(missing)}; train all three variants first")
    x = A.pivot_table(index=KEYS, columns="model", values="pred_effect").reset_index()
    x.columns = KEYS + [f"eff_{c}" for c in x.columns[len(KEYS):]]
    # The benchmark's own columns are identical across models, so take them from any one of them.
    x = x.merge(A[A.model == MODELS[0]][KEYS + ["EffectSize", "dist", "split"]], on=KEYS)

    # --- their side: one row per pair, with the log2 shift under each silencing choice
    P = pd.read_csv(f_puget, sep="\t")[
        KEYS + ["pred_base", "EffectSize", "split"] + [f"delta_{v}" for v in PVAR]]
    P = P.rename(columns={"pred_base": "base_rel", "split": "split_rel",
                          **{f"delta_{v}": f"d_rel_{v}" for v in PVAR}})
    n_ours, n_puget = len(x), len(P)
    x = x.merge(P, on=KEYS, suffixes=("", "_rel"))
    assert np.allclose(x.EffectSize, x.EffectSize_rel), "the two sides disagree on the measured effect"
    x = x.drop(columns=["EffectSize_rel"])
    for v in PVAR:
        x[f"eff_rel_{v}"] = frac_change(x.base_rel, x.base_rel + x[f"d_rel_{v}"])

    # Training exposure, per pipeline. Ours splits by CHROMOSOME, Puget splits by GENE, so the two
    # `split` columns are not comparable and each figure uses the one for the method it shows.
    x["ours_seen"], x["rel_seen"] = x.split.eq("train"), x.split_rel.eq("train")

    keep = (KEYS + ["EffectSize", "dist", "split", "split_rel", "ours_seen", "rel_seen", "base_rel"]
            + [f"eff_{m}" for m in MODELS] + [f"eff_rel_{v}" for v in PVAR])
    x[keep].to_csv(OUT, sep="\t", index=False)
    print(f"ours {n_ours:,} pairs | Puget {n_puget:,} pairs | both {len(x):,} "
          f"({int(x.Regulated.sum()):,} regulatory)")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
