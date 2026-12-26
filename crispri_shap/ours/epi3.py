"""Per-cell ATAC/DNase windows. The same maths as mixhic_epi.py, with the tracks passed in.

The v3 module reads module-level ATAC_BW / DNASE_BW constants, which is fine for a one-cell build and
useless for three. Everything else here -- the 250 kb window, the 100 bp binning, the validity rule,
the log2(x+1) duplicated-arm model input -- is copied unchanged so the two builds stay comparable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
import torch

from common import ARM_BP, N_BINS_ARM, tss_window
from extraction.bootstrap import ensure_sys_path

ensure_sys_path()


def raw_arms(genes: pd.DataFrame, atac_bw: Path, dnase_bw: Path) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2500, 2) raw 100 bp mean signal per gene window, and a validity mask.

    valid = the whole 250 kb window lies inside the chromosome. A gene invalid in ANY cell is
    dropped from the store, so the three cells share one gene set.
    """
    out = np.zeros((len(genes), N_BINS_ARM, 2), dtype=np.float32)
    valid = np.zeros(len(genes), dtype=bool)
    with pyBigWig.open(str(atac_bw)) as a, pyBigWig.open(str(dnase_bw)) as d:
        for chrom, idx in genes.groupby("chrom").indices.items():
            sigs = []
            for bw in (a, d):
                clen = int(bw.chroms()[chrom])
                v = np.asarray(bw.values(chrom, 0, clen, numpy=True), dtype=np.float32)
                v[np.isnan(v)] = 0.0
                sigs.append(v)
            clen = len(sigs[0])
            for i in idx:
                _, w0, w1 = tss_window(int(genes["tss"].iat[i]))
                if w0 < 0 or w1 > clen:
                    continue
                for k, v in enumerate(sigs):
                    seg = v[w0:w0 + ARM_BP]
                    out[i, :, k] = seg.reshape(N_BINS_ARM, 100).mean(1)
                valid[i] = True
    return out, valid


def to_model_input(arms: np.ndarray) -> np.ndarray:
    """(N, 2500, 2) raw -> (N, 5000, 2) log2(x+1) duplicated arms."""
    return np.log2(np.concatenate([arms, arms], axis=1) + 1.0).astype(np.float32)


def load_model(device: torch.device, encoder_id: str):
    from extraction.mixhic.extract_es_embeddings import resolve_checkpoint
    from extraction.mixhic.es_encoder import load_es_encoder_checkpoint

    model, _ = load_es_encoder_checkpoint(resolve_checkpoint(encoder_id), device=device)
    model.eval()
    return model


def embed(model, x: np.ndarray, device: torch.device, batch: int = 64) -> np.ndarray:
    """E-S [N, 1024]. The encoder is batch_first and in eval mode, so a gene's E does not depend on
    the other genes in its batch; batch 64 matches the upstream extraction script."""
    outs = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[s:s + batch])).to(device=device, dtype=torch.float32)
        outs.append(model.encode_epi(xb)["E_S"].float().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)
