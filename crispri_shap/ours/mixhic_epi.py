"""E inputs + E-S embeddings (shared by the E0 build, the perturbation and the diagnostics).

Input construction is identical to extraction/mixhic/preprocessing/run_e0_build.py:
  TSS bin (5 kb) +- 25 bins -> 250 kb, mean of bigWig values per 100 bp -> (2500, 2) [ATAC, DNase],
  duplicated to (5000, 2) (x = y TSS arms), then log2(x + 1).
v2 embedding = project-trained batch_first E-S encoder (extraction/mixhic/es_encoder.py), loaded from
es_checkpoints/{ENCODER_ID}/best.pt exactly as extraction/mixhic/extract_es_embeddings.py does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyBigWig
import torch

from common import ARM_BP, ATAC_BW, DNASE_BW, ENCODER_ID, N_BINS_ARM, tss_window
from extraction.bootstrap import ensure_sys_path

ensure_sys_path()


def raw_arms(genes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(N, 2500, 2) raw 100 bp mean signal per gene window, and valid mask (window inside chromosome)."""
    out = np.zeros((len(genes), N_BINS_ARM, 2), dtype=np.float32)
    valid = np.zeros(len(genes), dtype=bool)
    with pyBigWig.open(str(ATAC_BW)) as a, pyBigWig.open(str(DNASE_BW)) as d:
        for chrom, idx in genes.groupby("chrom").indices.items():
            sigs = []
            for bw in (a, d):
                clen = int(bw.chroms()[chrom])
                v = np.asarray(bw.values(chrom, 0, clen, numpy=True), dtype=np.float32)
                v[np.isnan(v)] = 0.0
                sigs.append(v)
            clen = len(sigs[0])
            for i in idx:
                _, start, end = tss_window(int(genes["tss"].iat[i]))
                if start < 0 or end > clen:
                    continue
                for ch, v in enumerate(sigs):
                    out[i, :, ch] = v[start:end].reshape(N_BINS_ARM, ARM_BP // N_BINS_ARM).mean(axis=1)
                valid[i] = True
    return out, valid


def to_model_input(arms: np.ndarray) -> np.ndarray:
    """(N, 2500, 2) raw -> (N, 5000, 2) log2(x+1) duplicated arms."""
    return np.log2(np.concatenate([arms, arms], axis=1) + 1.0).astype(np.float32)


def load_model(device: torch.device):
    from extraction.mixhic.extract_es_embeddings import resolve_checkpoint
    from extraction.mixhic.es_encoder import load_es_encoder_checkpoint

    model, _ = load_es_encoder_checkpoint(resolve_checkpoint(ENCODER_ID), device=device)
    model.eval()
    return model


@torch.no_grad()
def embed(model, x: np.ndarray, device: torch.device, batch: int = 64) -> np.ndarray:
    """E-S [N, 1024]. The v2 encoder is batch_first and in eval mode, so a gene's E does not depend on
    the other genes in its batch (checked in s5c_es_extract.py); batch 64 matches the extraction script."""
    outs = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[s:s + batch])).to(device=device, dtype=torch.float32)
        outs.append(model.encode_epi(xb)["E_S"].float().cpu().numpy())
    return np.concatenate(outs).astype(np.float32)
