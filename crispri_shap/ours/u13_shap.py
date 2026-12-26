"""Step 13: Shapley (SHAP) attribution of normal predictions for the 3-cell v3 models.

Port of k562_crispr/s11_shap.py to three_cell_v3. No silencing. Each input is one Shapley "player";
with 3-4 players the values are exact (all 2^n coalitions), not sampled. "Removing" a player gives it
the value of a random training row (interventional SHAP), averaged over K background rows.

Level 1 (model inputs):     C (ChromBERT + AccessConditioner), H (Hi-C), M (MIX-HIC E-S window)
Level 2 (raw data sources): ChromBERT (cell-independent), Hi-C, ATAC, DNase
    ATAC/DNase enter through both C (conditioner) and M (250 kb window): a removed assay is swapped in
    both, and C and M are recomputed with the frozen conditioner and E-S encoder.

THE 3-CELL DIFFERENCES vs the K562 script:
  * the store holds one row per (gene, cell), so the E0 epi cache is per cell and is stitched back
    into store-row order using the CELLS order asserted below;
  * only the rows actually needed (test + level-2 backgrounds) are materialised, so the epi array is
    ~0.5 GB instead of 2.4 GB;
  * the E-S cache is keyed so the two background-independent coalitions are embedded once, not once
    per background. Results are identical; it removes ~40 full encoder passes.

Genes: held-out final chromosomes (chr2/9/16/17) in all three cells. Predictions are log2(TPM+1),
averaged over the trained seeds of each architecture.
"""

from __future__ import annotations

import argparse
import itertools
import json
from math import factorial

import numpy as np
import pandas as pd
import torch

from access_c import encode, load_adapter
from common import CELLS, EXP, FOLD, RESULTS, STORE, WORK
from ge_gates.data.folds import build_fold
from ge_gates.data.scaling import scaled_arrays
from ge_gates.models.registry import make_model, predict
from ge_gates.paths import get_paths
from mixhic_epi import embed, load_model
from u8_crispri import MODELS, trained_units

E0_DIR = WORK / "e0_cache"
BW_FEATURES = WORK / "bw_features" / "human_bw_features.npz"
P1 = ["C", "H", "M"]                 # M is the manuscript name for the array stored under "E"
KEY = {"C": "C", "H": "H", "M": "E"}
P2 = ["ChromBERT", "Hi-C", "ATAC", "DNase"]


def shapley(f: dict, players: list[str]) -> dict[str, np.ndarray]:
    n = len(players)
    phi = {}
    for p in players:
        others = [q for q in players if q != p]
        tot = 0.0
        for r in range(n):
            for S in itertools.combinations(others, r):
                w = factorial(r) * factorial(n - r - 1) / factorial(n)
                tot = tot + w * (f[frozenset(S) | {p}] - f[frozenset(S)])
        phi[p] = tot
    return phi


def coalitions(players):
    return [frozenset(c) for r in range(len(players) + 1) for c in itertools.combinations(players, r)]


def nets():
    for m in MODELS:
        for seed, ckpt in trained_units(m):
            net = make_model(m, seed)
            net.load_state_dict(torch.load(ckpt, map_location="cpu"))
            yield m, seed, net


def load_epi(meta: pd.DataFrame, need: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """epi rows for `need` only, stitched from the per-cell E0 caches in store-row order."""
    pos = {int(r): i for i, r in enumerate(need)}
    out = None
    for cell in CELLS:
        blk = meta.index[meta["biosample"].to_numpy() == cell].to_numpy()
        lo, hi = int(blk.min()), int(blk.max()) + 1
        assert (blk == np.arange(lo, hi)).all(), f"{cell} rows are not contiguous"
        z = np.load(E0_DIR / cell / "epi_inputs.npz", allow_pickle=True)
        gi = np.asarray(z["gene_id"]).astype(str)
        assert (gi == meta["gene_id"].to_numpy()[lo:hi]).all(), f"{cell} E0 order != store order"
        a = z["epi_input"]
        if out is None:
            out = np.zeros((len(need), a.shape[1], a.shape[2]), np.float32)
        sel = need[(need >= lo) & (need < hi)]
        if len(sel):
            out[[pos[int(r)] for r in sel]] = a[sel - lo]
        del z, a
        print(f"  epi {cell}: {len(sel)} rows", flush=True)
    return out, pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k1", type=int, default=100, help="background rows for level 1")
    ap.add_argument("--k2", type=int, default=20, help="background rows for level 2")
    ap.add_argument("--max-test", type=int, default=0, help="smoke test: cap the test rows")
    args = ap.parse_args()
    smoke = args.max_test > 0
    rng = np.random.default_rng(0)

    get_paths(reload=True)
    dev = torch.device("cuda")
    fd = build_fold(EXP, FOLD, "final", unseal_final=True, need=("C", "H_center", "E"))
    arrays = scaled_arrays(fd)
    meta = fd.meta
    assert (meta["row"].to_numpy() == np.arange(len(meta))).all()
    test = np.sort(fd.eval_rows["final"])
    if smoke:
        test = test[rng.choice(len(test), args.max_test, replace=False)]
        test.sort()
    bg1 = rng.choice(fd.tr, args.k1, replace=False)
    bg2 = bg1[:args.k2]
    idx = np.arange(len(test))
    print(f"test rows {len(test)} ({meta.biosample.to_numpy()[test].tolist().count('K562')} K562); "
          f"K1={args.k1} K2={args.k2}", flush=True)

    # ---------------- level 2 inputs: recompute C and M for every mixed source ----------------
    st = {k: fd.scaler_stats[k] for k in ("C", "E")}
    sc = lambda k, x: ((x - st[k]["mean"]) / st[k]["scale"]).astype(np.float32)  # noqa: E731
    epi, epos = load_epi(meta, np.unique(np.concatenate([test, bg2])))
    bw = np.load(BW_FEATURES, allow_pickle=True)
    fa, fdn = np.asarray(bw["atac"], np.float32), np.asarray(bw["dnase"], np.float32)
    Cbase = np.asarray(np.load(STORE / "human" / "C.npy"), np.float32)
    assert len(fa) == len(Cbase) == len(meta), "bw features / C.npy / meta are not row-aligned"
    mix = load_model(dev)
    adapter, scalers = load_adapter(dev)
    E_of = lambda rows_a, rows_d: sc("E", embed(mix, np.stack(  # noqa: E731
        [epi[[epos[int(r)] for r in rows_a], :, 0], epi[[epos[int(r)] for r in rows_d], :, 1]], -1), dev))

    own = np.asarray(test)
    E_own = E_of(own, own)                                   # coalition {ATAC, DNase}: background-free
    L2, Ccache = [], {}
    for n_b, b in enumerate(bg2, start=1):
        rb = np.full(len(test), b)
        Ecache = {(True, True): E_own,
                  (True, False): E_of(own, rb),
                  (False, True): E_of(rb, own),
                  (False, False): np.repeat(E_of(rb[:1], rb[:1]), len(test), 0)}
        d = {}
        for S in coalitions(P2):
            ra = own if "ATAC" in S else rb
            rd = own if "DNase" in S else rb
            rc = own if "ChromBERT" in S else rb
            ck = (int(b), "ChromBERT" in S, "ATAC" in S, "DNase" in S)
            if ck not in Ccache:
                Ccache[ck] = sc("C", encode(adapter, scalers, Cbase[rc], fa[ra], fdn[rd], dev))
            d[S] = {"C": Ccache[ck], "E": Ecache[("ATAC" in S, "DNase" in S)],
                    "H": arrays["H"][own if "Hi-C" in S else rb]}
        L2.append(d)
        print(f"level-2 inputs {n_b}/{len(bg2)}", flush=True)
    full = L2[0][frozenset(P2)]
    chk = {"C_all_own_vs_model_input_max_abs": float(np.abs(full["C"] - arrays["C"][test]).max()),
           "M_all_own_vs_model_input_max_abs": float(np.abs(full["E"] - arrays["E"][test]).max())}
    print(json.dumps(chk), flush=True)

    # ---------------- Shapley per architecture x seed ----------------
    acc, summary = {}, {"n_test_genes": int(len(test)), "K_level1": args.k1, "K_level2": args.k2,
                        "level2_recompute_check": chk, "models": {}}
    for m, seed, net in nets():
        net.to(dev).eval()
        o = {KEY[k]: arrays[KEY[k]][test] for k in P1}
        pred = predict(net, m, o, idx, dev)
        f1 = {S: 0.0 for S in coalitions(P1)}
        for b in bg1:
            for S in f1:
                x = {KEY[k]: o[KEY[k]] if k in S else np.repeat(arrays[KEY[k]][b][None], len(test), 0)
                     for k in P1}
                f1[S] = f1[S] + predict(net, m, x, idx, dev) / args.k1
        f2 = {S: 0.0 for S in coalitions(P2)}
        for d in L2:
            for S in f2:
                f2[S] = f2[S] + predict(net, m, d[S], idx, dev) / args.k2
        phi1, phi2 = shapley(f1, P1), shapley(f2, P2)
        assert np.allclose(f1[frozenset(P1)], pred, atol=1e-4), "level-1 grand coalition != prediction"
        assert np.allclose(f2[frozenset(P2)], pred, atol=1e-3), "level-2 grand coalition != prediction"
        a = acc.setdefault(m, {"pred": [], "base1": [], "base2": [],
                               **{f"L1_{p}": [] for p in P1}, **{f"L2_{p}": [] for p in P2}})
        a["pred"].append(pred)
        a["base1"].append(f1[frozenset()])
        a["base2"].append(f2[frozenset()])
        for p in P1:
            a[f"L1_{p}"].append(phi1[p])
        for p in P2:
            a[f"L2_{p}"].append(phi2[p])
        print(f"{m} seed {seed}: mean|phi| L1 "
              + " ".join(f"{p}={np.abs(phi1[p]).mean():.3f}" for p in P1) + " | L2 "
              + " ".join(f"{p}={np.abs(phi2[p]).mean():.3f}" for p in P2), flush=True)

    y, rows = meta["y"].to_numpy()[test], []
    for m, a in acc.items():
        g = pd.DataFrame({"model": m, "row": test, "biosample": meta["biosample"].to_numpy()[test],
                          "gene_symbol": meta["gene_symbol"].to_numpy()[test], "observed_y": y,
                          **{k: np.mean(v, axis=0) for k, v in a.items()}})
        rows.append(g)
        imp = lambda ps, lv: {p: float(g[f"{lv}_{p}"].abs().mean()) for p in ps}  # noqa: E731
        i1, i2 = imp(P1, "L1"), imp(P2, "L2")
        summary["models"][m] = {
            "n_seeds": len(a["pred"]),
            "level1_mean_abs_shap": i1, "level1_share": {p: v / sum(i1.values()) for p, v in i1.items()},
            "level2_mean_abs_shap": i2, "level2_share": {p: v / sum(i2.values()) for p, v in i2.items()},
            "level1_mean_signed_shap": {p: float(g[f"L1_{p}"].mean()) for p in P1},
            "level2_mean_signed_shap": {p: float(g[f"L2_{p}"].mean()) for p in P2},
            "base_value_level1": float(g.base1.mean()), "base_value_level2": float(g.base2.mean()),
            "additivity_max_err_level1": float(np.abs(g.base1 + g[[f"L1_{p}" for p in P1]].sum(1) - g.pred).max()),
            "additivity_max_err_level2": float(np.abs(g.base2 + g[[f"L2_{p}" for p in P2]].sum(1) - g.pred).max()),
        }
    tag = "_SMOKE" if smoke else ""
    pd.concat(rows, ignore_index=True).to_csv(RESULTS / f"shap_genes{tag}.tsv", sep="\t", index=False)
    (RESULTS / f"shap_summary{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
