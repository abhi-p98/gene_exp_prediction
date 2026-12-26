"""Step v2: 1 kb sequence embeddings for a list of jobs, with an optional blanked span (CRISPRi on the sequence input).

Run in the encoder's own environment:
  envs/alphagenome-pytorch/bin/python validation/v2_embed.py --model alphagenome --jobs results/jobs_alphagenome.tsv
  envs/enformer-pytorch/bin/python   validation/v2_embed.py --model enformer    --jobs results/jobs_enformer.tsv

Everything is Puget's own embedding code (data_preprocessing/embed_*_1kb.py): same model loading, fp32, same
forward tap (AlphaGenome post_embedder, Enformer post_pointwise), same 1 kb mean pooling, same one-hot and
minus-strand reverse complement. The only addition: bases in [mask_start, mask_end) (genomic coordinates) are set to N
(all-zero one-hot, the encoders' convention for unknown bases) BEFORE the reverse complement. mask_start = -1 = no mask.
Output: results/emb_<model>.npy (n_jobs, n_bins, 3072) float16, filled in order; resumable (progress file).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import csv
import torch
from numpy.lib.format import open_memmap
from pyfaidx import Fasta

ROOT = Path(os.environ.get("PUGET_WORK", Path.home() / "puget_validation"))
# The Puget workspace: holds the Noble-Lab clone as Puget/, its conda envs as envs/, and
# results/. It is NOT in this repo -- see crispri_shap/puget/README.md. Override with PUGET_WORK.
PUGET = ROOT / "Puget"
sys.path.insert(0, str(PUGET / "data_preprocessing"))

SPEC = {"alphagenome": ("embed_alphagenome_524k_post_embedder_1kb", 524288, 512),
        "enformer": ("embed_enformer_196k_post_pointwise_1kb", 196608, 192)}


def one_hot(fa, chrom, start, end, strand, m0, m1, L, mod) -> np.ndarray:
    seq = str(fa[chrom][start:end]).upper()
    assert len(seq) == L
    arr = np.zeros((L, 4), np.float32)
    idx = np.frombuffer(seq.encode(), dtype=np.uint8)
    for base, j in mod.BASE_TO_INDEX.items():
        arr[idx == ord(base), j] = 1.0
    if m0 >= 0:
        a, b = max(m0, start) - start, min(m1, end) - start
        if b > a:
            arr[a:b] = 0.0
    if strand == "-":
        arr = arr[::-1][:, mod.RC_INDEX].copy()
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=SPEC, required=True)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="only check one-hot equality with Puget's function")
    ap.add_argument("--out-stem", default=None,
                    help="basename for results/emb_<stem>.npy; defaults to --model. Use it to embed a "
                         "second job list (e.g. the full gene set for retraining) without overwriting "
                         "the CRISPRi embeddings.")
    a = ap.parse_args()
    modname, L, nb = SPEC[a.model]
    mod = importlib.import_module(modname)
    with open(a.jobs) as fh:
        J = list(csv.DictReader(fh, delimiter="\t"))
    for r in J:
        for k in ("start", "end", "mask_start", "mask_end"):
            r[k] = int(r[k])
    fa = Fasta(str(PUGET / "data" / "hg38.fa"), as_raw=True, sequence_always_upper=True)

    # our one-hot without a mask must equal Puget's one_hot_from_region exactly
    unmasked = [r for r in J if r["mask_start"] < 0]
    for r in unmasked[:3] + [r for r in unmasked if r["strand"] == "-"][:2]:
        ours = one_hot(fa, r["chrom"], r["start"], r["end"], r["strand"], -1, -1, L, mod)
        theirs = mod.one_hot_from_region(fa, (r["chrom"], r["start"], r["end"], r["gene"], r["strand"])).numpy()
        assert np.array_equal(ours, theirs), r["gene"]
    print("one-hot matches Puget's one_hot_from_region on 5 genes", flush=True)
    if a.check:
        return

    stem = a.out_stem or a.model
    out = ROOT / "results" / f"emb_{stem}.npy"
    prog = ROOT / "results" / f"emb_{stem}.progress.json"
    if out.exists() and prog.exists():
        E = open_memmap(out, mode="r+")
        done = json.loads(prog.read_text())["done"]
        assert E.shape == (len(J), nb, 3072)
    else:
        E = open_memmap(out, mode="w+", dtype=np.float16, shape=(len(J), nb, 3072))
        done = 0
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    if a.model == "alphagenome":
        model = mod.load_model(SimpleNamespace(checkpoint=str(PUGET / "data" / "model_fold_1.safetensors")), dev)
        fwd = lambda x: mod.pool_1kb_ncl(model.encode(x, mod.ORGANISM_HUMAN, resolutions=(128,), channels_last=False)["embeddings_128bp"], 8)  # noqa: E731
    else:
        model = mod.load_model(SimpleNamespace(pretrained_name="EleutherAI/enformer-official-rough"), dev)
        fwd = lambda x: mod.pool_1kb(model(x, return_only_embeddings=True), 8)  # noqa: E731
    t0 = time.time()
    for i in range(done, len(J)):
        r = J[i]
        x = torch.from_numpy(one_hot(fa, r["chrom"], r["start"], r["end"], r["strand"], r["mask_start"], r["mask_end"], L, mod))
        E[i] = fwd(x[None].to(dev))[0].cpu().numpy().astype(np.float16)
        if (i + 1) % 25 == 0 or i + 1 == len(J):
            E.flush()
            prog.write_text(json.dumps({"done": i + 1}))
            el = time.time() - t0
            print(f"{i + 1}/{len(J)} jobs, {el / (i + 1 - done):.2f} s/job", flush=True)
    print("EMBED_DONE", flush=True)


if __name__ == "__main__":
    main()
