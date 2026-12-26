"""Step 9: independent checks of every stage of the perturbation pipeline.

A. Coordinates   - CRISPR chromStart/End are hg38 and land on accessible chromatin in our tracks
                   (vs the file's own DHS.RPM / H3K27ac.RPM, and vs random positions in the same window).
B. TSS/distance  - our TSS and element distance agree with the benchmark's startTSS / distanceToTSS.
C. Labels        - y = log2(TPM+1) puts known K562 genes where they should be.
D. Zeroing       - perturbed input differs from baseline in exactly the element bins, in both channels and both arms.
E. Sensitivity   - how far E and C move under enhancer silencing vs. other input changes, and how much the
                   models' predictions depend on each input at all (v2: C = ChromBERT + AccessAdapter).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from common import CRISPR_CELL, CRISPR_TSV, EXP, FOLD, RESULTS, tss_window
from ge_gates.data.folds import build_fold
from ge_gates.data.scaling import scaled_arrays
from ge_gates.models.registry import make_model, predict
from ge_gates.paths import get_paths
from mixhic_epi import raw_arms, to_model_input
from u8_crispri import MODELS, pairs_in_window, trained_units   # renamed: s6_perturb -> u8_crispri
from silence import Silencer

rng = np.random.default_rng(0)
out: dict = {}


def main() -> None:
    get_paths(reload=True)
    device = torch.device("cuda")
    fd = build_fold(EXP, FOLD, "final", unseal_final=True, need=("C", "H_center", "E"))
    arrays = scaled_arrays(fd)
    meta = fd.meta
    crispr = pd.read_csv(CRISPR_TSV, sep="\t")
    pairs = pairs_in_window(meta)

    # ---------------- A. coordinates ----------------
    nm = crispr["name"].str.extract(r"\|(chr[^:]+):(\d+)-(\d+)")
    crispr["name_start"] = nm[1].astype(float)
    out["A_name_vs_chromStart"] = {
        "frac_name_coord_equal_chromStart": float((crispr["name_start"] == crispr["chromStart"]).mean()),
        "median_abs_offset_bp": float((crispr["name_start"] - crispr["chromStart"]).abs().median()),
        "note": "pipeline uses chromStart/chromEnd; name coordinates are only an ID",
    }
    gm = meta.iloc[pairs["row"].to_numpy()].rename(columns={"chromosome": "chrom"}).reset_index(drop=True)
    arms, _ = raw_arms(gm)
    L = (pairs["b1"] - pairs["b0"]).to_numpy()
    elem_dnase = np.array([arms[i, b0:b1, 1].mean() for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1))])
    elem_atac = np.array([arms[i, b0:b1, 0].mean() for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1))])
    rand_dnase = []
    for i, l in enumerate(L):
        s = rng.integers(0, 2500 - l)
        rand_dnase.append(arms[i, s:s + l, 1].mean())
    rand_dnase = np.array(rand_dnase)
    # same check with element shifted 20 kb (should lose the signal if coords are right)
    shift_dnase = []
    for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1)):
        s = b0 + 200 if b1 + 200 <= 2500 else b0 - 200
        shift_dnase.append(arms[i, s:s + (b1 - b0), 1].mean())
    shift_dnase = np.array(shift_dnase)
    pairs["our_dnase"], pairs["our_atac"] = elem_dnase, elem_atac
    out["A_coordinates"] = {
        "spearman_our_dnase_vs_file_DHS.RPM": float(spearmanr(elem_dnase, pairs["DHS.RPM"]).statistic),
        "spearman_our_atac_vs_file_DHS.RPM": float(spearmanr(elem_atac, pairs["DHS.RPM"]).statistic),
        "spearman_our_dnase_vs_file_H3K27ac.RPM": float(spearmanr(elem_dnase, pairs["H3K27ac.RPM"]).statistic),
        "median_dnase_at_element": float(np.median(elem_dnase)),
        "median_dnase_random_same_window": float(np.median(rand_dnase)),
        "median_dnase_element_shifted_20kb": float(np.median(shift_dnase)),
        "frac_elements_brighter_than_random": float((elem_dnase > rand_dnase).mean()),
    }

    # ---------------- B. TSS / distance ----------------
    out["B_tss"] = {
        "n_pairs_scored": int(len(pairs)),
        "median_tss_mismatch_bp": float(pairs["tss_mismatch_bp"].median()),
        "frac_tss_mismatch_le_1kb": float((pairs["tss_mismatch_bp"] <= 1000).mean()),
        "spearman_our_dist_vs_file_distanceToTSS": float(
            spearmanr(pairs["dist_model_tss"], pairs["distanceToTSS"]).statistic),
        "median_abs_dist_diff_bp": float((pairs["dist_model_tss"] - pairs["distanceToTSS"]).abs().median()),
    }

    # ---------------- C. labels ----------------
    known = ["HBG1", "HBG2", "HBZ", "GATA1", "TAL1", "LMO2", "MYC", "GAPDH", "ACTB", "ALB", "INS", "CD3E", "PTPRC", "SPI1"]
    # K562 block only: the store has one row per (gene, cell), so a gene_symbol index over the
    # whole meta returns three rows per gene. These are K562 marker genes, so K562 is the right one.
    m = meta[meta.biosample == CRISPR_CELL].set_index("gene_symbol")
    out["C_labels_TPM"] = {g: round(float(m.loc[g, "mean_TPM"]), 1) for g in known if g in m.index}
    out["C_labels_cell"] = CRISPR_CELL
    cg = crispr.drop_duplicates("measuredGeneEnsemblId")
    out["C_crispr_genes_in_store"] = f"{int(cg.measuredGeneEnsemblId.isin(meta.gene_id).sum())}/{len(cg)}"

    # ---------------- D. zeroing ----------------
    pert = arms.copy()
    for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1)):
        pert[i, b0:b1, :] = 0.0
    xb, xp = to_model_input(arms), to_model_input(pert)
    changed = (xb != xp)
    expected = np.zeros_like(changed)
    for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1)):
        for off in (0, 2500):
            expected[i, off + b0:off + b1, :] = arms[i, b0:b1, :] > 0  # bins already 0 can't change
    bp_cov = ((pairs.b1 - pairs.b0) * 100) / (pairs.chromEnd - pairs.chromStart)
    out["D_zeroing"] = {
        "changed_bins_exactly_match_element_bins": bool((changed == expected).all()),
        "perturbed_values_in_element_all_zero": bool(all((xp[i, b0:b1] == 0).all() and (xp[i, 2500 + b0:2500 + b1] == 0).all()
                                                         for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1)))),
        "median_element_bp": float((pairs.chromEnd - pairs.chromStart).median()),
        "median_zeroed_bp_over_element_bp": float(bp_cov.median()),
        "median_frac_window_signal_removed_dnase": float(np.median(
            [arms[i, b0:b1, 1].sum() / max(arms[i, :, 1].sum(), 1e-9) for i, (b0, b1) in enumerate(zip(pairs.b0, pairs.b1))])),
    }

    # ---------------- E. sensitivity ----------------
    sil = Silencer(fd, device)
    sub = rng.choice(len(pairs), size=min(400, len(pairs)), replace=False)
    rows = pairs["row"].to_numpy()[sub]
    a = arms[sub]
    enh = [[(int(pairs.b0.iat[i]), int(pairs.b1.iat[i]))] for i in sub]
    rnd = []  # control: same number of bins at a random place in the window
    for i in sub:
        s0 = int(rng.integers(0, 2500 - L[i]))
        rnd.append([(s0, s0 + int(L[i]))])
    B = sil.inputs(rows, a, [[] for _ in sub])
    Sp = sil.inputs(rows, a, enh)
    Sr = sil.inputs(rows, a, rnd)
    Sz = sil.inputs(rows, a, [[(0, 2500)] for _ in sub])
    for key, store_key in (("E", "E"), ("C", "C")):
        X_all = np.asarray(fd._store[store_key], dtype=np.float32)
        perm = rng.permutation(len(X_all))[:2000]
        between = np.linalg.norm(X_all[perm[:1000]] - X_all[perm[1000:]], axis=1)
        out[f"{key}_shift_l2"] = {
            "enhancer_silenced_median": float(np.median(np.linalg.norm(Sp[f"{key}_raw"] - B[f"{key}_raw"], axis=1))),
            "random_same_size_region_silenced_median": float(np.median(np.linalg.norm(Sr[f"{key}_raw"] - B[f"{key}_raw"], axis=1))),
            "whole_window_silenced_median": float(np.median(np.linalg.norm(Sz[f"{key}_raw"] - B[f"{key}_raw"], axis=1))),
            "between_two_random_genes_median": float(np.median(between)),
        }

    base = {k: arrays[k][rows] for k in ("C", "H", "E")}
    other = rng.permutation(len(arrays["E"]))[:len(rows)]
    variants = {
        "enhancer_silenced": {**base, "C": Sp["C"], "E": Sp["E"]},
        "random_region_silenced": {**base, "C": Sr["C"], "E": Sr["E"]},
        "whole_window_silenced": {**base, "C": Sz["C"], "E": Sz["E"]},
        "E_from_random_other_gene": {**base, "E": arrays["E"][other]},
        "C_from_random_other_gene": {**base, "C": arrays["C"][other]},
        "H_from_random_other_gene": {**base, "H": arrays["H"][other]},
    }
    idx = np.arange(len(rows))
    out["E_model_response_median_abs_delta_log2"] = {}
    for mname in MODELS:
        res = {k: [] for k in variants}
        for seed, ckpt in trained_units(mname):
            net = make_model(mname, seed)
            net.load_state_dict(torch.load(ckpt, map_location="cpu"))
            net.to(device).eval()
            yb = predict(net, mname, base, idx, device)
            for k, v in variants.items():
                res[k].append(predict(net, mname, v, idx, device) - yb)
        out["E_model_response_median_abs_delta_log2"][mname] = {
            k: float(np.median(np.abs(np.mean(v, axis=0)))) for k, v in res.items()}
        out["E_model_response_median_abs_delta_log2"][mname]["note"] = (
            "silencing variants change C and E together (v2); H never changes")

    (RESULTS / "verification.json").write_text(json.dumps(out, indent=2) + "\n")
    pairs.to_csv(RESULTS / "verification_pairs.tsv", sep="\t", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
