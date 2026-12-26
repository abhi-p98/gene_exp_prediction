"""Step v4: Puget predictions in K562 (released checkpoints, nothing retrained) for the three checks.

  normal  : K562 expression of Puget's held-out test genes (sanity check, like gate figure 1)
  crispri : each CRISPRi element silenced in the inputs Puget reads, three ways:
              seq  = element's DNA blanked to N, re-embedded by the frozen AlphaGenome / Enformer (step v2)
              hic  = element's 1 kb Hi-C rows and columns set to 0 contacts in the K562 O/E window
              both = both at once
            predicted change = silenced - unsilenced (log2(TPM+1) units, as Puget predicts)
  shap    : exact Shapley values on the K562 test genes. Level 1 players: sequence, Hi-C.
            Level 2: promoter sequence (Puget's 4 promoter bins), distal sequence, Hi-C.
            A removed player takes a random other K562 test gene's value (interventional SHAP), averaged over
            K backgrounds; contributions add up to the prediction exactly (checked).
Inputs are built exactly as Puget's SeqHiCDataset does (_dense_from_entry -> nan_to_num -> _apply_hic_transform 'log'),
and the model runs under the same fp16 autocast as scripts/infer_puget.py.
Usage: envs/Puget/bin/python validation/v4_predict.py --model alphagenome|enformer --what normal,crispri,shap
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(os.environ.get("PUGET_WORK", Path.home() / "puget_validation"))
# The Puget workspace: holds the Noble-Lab clone as Puget/, its conda envs as envs/, and
# results/. It is NOT in this repo -- see crispri_shap/puget/README.md. Override with PUGET_WORK.
PUGET = ROOT / "Puget"
sys.path.insert(0, str(PUGET))
from puget.puget_data import _apply_hic_transform, _dense_from_entry  # noqa: E402
from puget.puget_model import BiasModel, VariantLit  # noqa: E402

RES = ROOT / "results"
K562_HIC = "ENCFF621AIY"
# name -> (training config, checkpoint, gene manifest, data stem).
#
# The data stem names the jobs/embedding/Hi-C-window files this model scores. It is separate from
# the model name so a retrained checkpoint can reuse an existing CRISPRi job set unchanged: the
# element-gene pairs, the 196 kb windows and the sequence embeddings depend on the gene table and
# the encoder, not on which cells the head was trained on. Config and checkpoint may be absolute
# paths (a retrain of ours) or relative to Puget/ (a released model).
CFG = {"alphagenome": ("configs/training/borzoi_split_puget_alphagenome.yaml",
                       "data/trained_models/borzoi_split/puget_alphagenome_best.ckpt",
                       "borzoi_data/Borzoi_gene_manifest.csv", "alphagenome"),
       "enformer": ("configs/training/enformer_split_puget.yaml",
                    "data/trained_models/enformer_split/puget_enformer_best.ckpt",
                    "enformer_data/Enformer_gene_manifest.csv", "enformer"),
       # Puget-Enformer retrained on K562 alone, to match how our gate models are trained.
       # Same architecture and recipe; see retrain_k562/.
       "enformer_k562": (str(ROOT / "retrain_k562" / "config_enformer_k562only.yaml"),
                         str(ROOT / "retrain_k562" / "model" / "puget_enformer_k562only_best.ckpt"),
                         "enformer_data/Enformer_gene_manifest.csv", "enformer")}


def _under_puget(p):
    """Absolute paths are ours; relative ones live inside the Puget clone."""
    return Path(p) if os.path.isabs(str(p)) else PUGET / p


class Puget:
    def __init__(self, name: str):
        cfg_p, ckpt, man, stem = CFG[name]
        self.stem = stem
        self.cfg = yaml.safe_load(open(_under_puget(cfg_p)))
        assert self.cfg["hic_transform"] == "log" and self.cfg["hic_semantics"] == "oe_scale"
        self.n = int(self.cfg["n_cols"])
        self.dev = torch.device("cuda")
        torch.set_float32_matmul_precision(str(self.cfg.get("float32_matmul_precision", "high")))
        self.model = VariantLit.load_from_checkpoint(
            str(_under_puget(ckpt)), model=BiasModel(seq_input_dim=self.cfg["embed_dim"], n_cols=self.n,
                                               output_activation=self.cfg["output_activation"], **self.cfg["model"]),
            map_location="cpu").eval().to(self.dev)
        m = self.model.model
        self.p0, self.np_ = int(m.p0), int(m.promoter_tokens)
        self.J = pd.read_csv(RES / f"jobs_{stem}.tsv", sep="\t")
        self.E = np.load(RES / f"emb_{stem}.npy", mmap_mode="r")
        assert self.E.shape == (len(self.J), self.n, self.cfg["embed_dim"])
        win = {}
        for sp in ("train", "valid", "test"):
            with open(RES / "hic_windows" / stem / sp / f"{K562_HIC}.pkl", "rb") as f:
                win.update(pickle.load(f))
        self.win = win
        M = pd.read_csv(PUGET / "outputs" / man)
        self.label = dict(zip(M.gene_id, M[K562_HIC]))          # K562 log2(TPM+1) (manifest column = K562 Hi-C accession)

    def dense(self, r) -> np.ndarray | None:
        e = self.win.get(f"{r.chrom}:{int(r.start)},{int(r.end)}")
        if e is None or bool(e.get("is_empty", int(np.asarray(e["row"]).size == 0))):
            return None                                           # Puget's loader drops these too
        assert str(e.get("source_semantics", "")).lower() == "oe_scale"
        d = _dense_from_entry(self.n, self.n, np.asarray(e["row"], np.int16), np.asarray(e["col"], np.int16),
                              np.asarray(e["data"], np.float16), e)
        return np.nan_to_num(d)

    def img(self, dense: np.ndarray, zero: tuple[int, int] | None = None) -> np.ndarray:
        if zero is not None:
            dense = dense.copy()
            dense[zero[0]:zero[1], :] = 0.0
            dense[:, zero[0]:zero[1]] = 0.0
        return _apply_hic_transform(dense, "log")

    @torch.inference_mode()
    def predict(self, imgs: np.ndarray, seqs: np.ndarray, bs: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(imgs), bs):
            i = torch.from_numpy(np.ascontiguousarray(imgs[s:s + bs], np.float32)).unsqueeze(1).to(self.dev)
            q = torch.from_numpy(np.ascontiguousarray(seqs[s:s + bs], np.float16)).to(self.dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out.append(self.model(i, q).float().cpu().numpy().reshape(-1))
        return np.concatenate(out)


def run_normal(p: Puget, name: str) -> dict:
    T = p.J[(p.J.kind == "base") & (p.J.split == "test")]
    keep, imgs = [], []
    for j, r in T.iterrows():
        d = p.dense(r)
        if d is not None:
            keep.append(j)
            imgs.append(p.img(d))
    pred = p.predict(np.stack(imgs), np.asarray(p.E[keep]))
    y = np.array([p.label[g] for g in p.J.gene_id[keep]])
    from scipy.stats import pearsonr, spearmanr
    res = {"n_test_genes": len(keep), "n_dropped_no_hic": int(len(T) - len(keep)),
           "pearson": float(pearsonr(pred, y)[0]), "spearman": float(spearmanr(pred, y)[0]),
           "mse": float(np.mean((pred - y) ** 2))}
    pd.DataFrame({"gene_id": p.J.gene_id[keep].values, "gene": p.J.gene[keep].values, "pred": pred, "y": y}).to_csv(
        RES / f"normal_{name}.tsv", sep="\t", index=False)
    print("normal run", json.dumps(res), flush=True)
    return res


def run_crispri(p: Puget, name: str) -> None:
    # pairs_* is an INPUT keyed by the data stem (which gene table / window size produced it),
    # while every output below is keyed by the model name.
    X = pd.read_csv(RES / f"pairs_{p.stem}.tsv", sep="\t")
    rows = []
    for g, G in X.groupby("gene_id", sort=False):
        d = p.dense(p.J.iloc[int(G.base_job.iloc[0])])
        if d is None:
            continue
        base_img = p.img(d)
        bj = int(G.base_job.iloc[0])
        imgs = [base_img]
        seqs = [p.E[bj]]
        for _, r in G.iterrows():
            z = (int(r.bin0), int(r.bin1))
            hic_img = p.img(d, z)
            imgs += [base_img, hic_img, hic_img]
            seqs += [p.E[int(r.masked_job)], p.E[bj], p.E[int(r.masked_job)]]
        pr = p.predict(np.stack(imgs), np.stack(seqs))
        base = pr[0]
        for k, (_, r) in enumerate(G.iterrows()):
            s, h, b = pr[1 + 3 * k: 4 + 3 * k]
            rows.append({**r.to_dict(), "pred_base": base, "delta_seq": s - base, "delta_hic": h - base, "delta_both": b - base,
                         "label_K562": p.label[g]})
    out = pd.DataFrame(rows)
    out.to_csv(RES / f"crispri_{name}.tsv", sep="\t", index=False)
    print(f"crispri: {len(out)} pairs scored ({int(out.Regulated.sum())} hits); dropped "
          f"{len(X) - len(out)} with no K562 Hi-C window", flush=True)


def shapley(players: list[str], value) -> dict[str, np.ndarray]:
    """Exact Shapley values; value(frozenset) -> per-gene array."""
    n = len(players)
    cache = {frozenset(S): value(frozenset(S)) for k in range(n + 1) for S in itertools.combinations(players, k)}
    phi = {}
    for pl in players:
        others = [q for q in players if q != pl]
        tot = 0
        for k in range(n):
            for S in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                tot = tot + w * (cache[frozenset(S) | {pl}] - cache[frozenset(S)])
        phi[pl] = tot
    phi["_base"] = cache[frozenset()]
    phi["_full"] = cache[frozenset(players)]
    return phi


def run_shap(p: Puget, name: str, K1: int, K2: int) -> None:
    T = p.J[(p.J.kind == "base") & (p.J.split == "test")]
    keep, imgs = [], []
    for j, r in T.iterrows():
        d = p.dense(r)
        if d is not None:
            keep.append(j)
            imgs.append(p.img(d).astype(np.float16))
    imgs = np.stack(imgs)
    seqs = np.asarray(p.E[keep])                                    # (N, n, 3072) fp16
    N = len(keep)
    prom = np.zeros(p.n, bool)
    prom[p.p0:p.p0 + p.np_] = True
    rng = np.random.default_rng(0)

    def value_fn(K, parts):
        bg = rng.integers(0, N - 1, size=(K, N))
        bg = bg + (bg >= np.arange(N))                              # a different gene, never itself
        def value(S):
            acc = np.zeros(N)
            for k in range(K):
                b = bg[k]
                im = imgs if "Hi-C" in S else imgs[b]
                if parts == 1:
                    sq = seqs if "sequence" in S else seqs[b]
                else:
                    sq = np.where(prom[None, :, None], seqs if "promoter sequence" in S else seqs[b],
                                  seqs if "distal sequence" in S else seqs[b])
                acc += p.predict(im, sq, bs=128)
            return acc / K
        return value

    t0 = time.time()
    phi1 = shapley(["sequence", "Hi-C"], value_fn(K1, 1))
    print(f"level 1 done {time.time() - t0:.0f}s", flush=True)
    phi2 = shapley(["promoter sequence", "distal sequence", "Hi-C"], value_fn(K2, 2))
    print(f"level 2 done {time.time() - t0:.0f}s", flush=True)
    for phi in (phi1, phi2):
        players = [k for k in phi if not k.startswith("_")]
        err = np.abs(phi["_base"] + sum(phi[k] for k in players) - phi["_full"]).max()
        assert err < 1e-4, err
    full = p.predict(imgs, seqs, bs=128)   # same batch size as the Shapley calls: fp16 autocast is batch-dependent
    d_full = float(np.abs(phi1["_full"] - full).max())
    print(f"full-coalition vs direct prediction, max abs diff {d_full:.2e}", flush=True)
    assert d_full < 1e-2, d_full
    df = pd.DataFrame({"gene_id": p.J.gene_id[keep].values, "gene": p.J.gene[keep].values,
                       "y": [p.label[g] for g in p.J.gene_id[keep]], "pred": full,
                       **{f"L1_{k}": v for k, v in phi1.items()}, **{f"L2_{k}": v for k, v in phi2.items()}})
    df.to_csv(RES / f"shap_{name}.tsv", sep="\t", index=False)
    summ = {lvl: {k: float(np.abs(v).mean()) for k, v in ph.items() if not k.startswith("_")}
            for lvl, ph in (("level1", phi1), ("level2", phi2))}
    for lvl in summ:
        tot = sum(summ[lvl].values())
        summ[lvl] = {k: {"mean_abs": v, "share": v / tot} for k, v in summ[lvl].items()}
    summ.update({"n_genes": N, "K_level1": K1, "K_level2": K2})
    (RES / f"shap_{name}.json").write_text(json.dumps(summ, indent=1))
    print("shap", json.dumps(summ), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=CFG, required=True)
    ap.add_argument("--what", default="normal,crispri,shap")
    ap.add_argument("--k1", type=int, default=50)
    ap.add_argument("--k2", type=int, default=20)
    a = ap.parse_args()
    p = Puget(a.model)
    what = a.what.split(",")
    if "normal" in what:
        json.dump(run_normal(p, a.model), open(RES / f"normal_{a.model}.json", "w"), indent=1)
    if "crispri" in what:
        run_crispri(p, a.model)
    if "shap" in what:
        run_shap(p, a.model, a.k1, a.k2)
    print("V4_DONE", a.model, flush=True)


if __name__ == "__main__":
    main()
