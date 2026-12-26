"""v2 C input: base ChromBERT region embedding + AccessAdapter driven by K562 ATAC/DNase.

The adapter reads 8 summaries of each assay around the gene's ChromBERT 1 kb region (region = the 1 kb block
holding the TSS): the region itself, its 250/500 bp core, 1 kb flanks, +-2 kb and +-5 kb means
(FEATURE_NAMES in extraction/chrombert/access_pipeline.py). Feature math is copied from
extraction/chrombert/extract_bw_features._extract_one_bw, with optional zeroed spans so the same code makes
the silenced inputs. Encoding = extraction/chrombert/access_pipeline.encode_access_C on chosen rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyBigWig
import torch

from common import ACCESS_ID, ATAC_BW, DNASE_BW

HALF = 5000  # the adapter never looks further than +-5 kb from the region midpoint


def regions(meta: pd.DataFrame) -> pd.DataFrame:
    """ChromBERT 1 kb region of each row (checked = hg38_1kb_gene_meta start/end for all store genes)."""
    s = (meta["tss"].to_numpy(np.int64) // 1000) * 1000
    return pd.DataFrame({"chrom": meta["chromosome"].astype(str).to_numpy(), "start": s, "end": s + 1000})


def _features(vals: np.ndarray, w0: int, s: int, e: int, m: int) -> tuple:
    w1 = w0 + len(vals)

    def wmean(a: int, b: int) -> float:
        aa = max(w0, a) - w0
        bb = min(w1, b) - w0
        if bb <= aa:
            return 0.0
        return float(vals[aa:bb].mean())

    f0 = wmean(m - 125, m + 125)
    f1 = wmean(m - 250, m + 250)
    f2 = wmean(s, e)
    f3 = max(wmean(s + k * 200, min(s + (k + 1) * 200, e)) for k in range(5))
    f4 = wmean(s - 1000, s)
    f5 = wmean(e, e + 1000)
    f6 = wmean(m - 2000, m + 2000)
    f7 = float(vals.mean()) if len(vals) else 0.0
    return (f0, f1, f2, f3, f4, f5, f6, f7)


def bw_features(reg: pd.DataFrame, zero_spans: list | None = None,
                zero_assays: tuple[str, ...] = ("atac", "dnase")) -> tuple[np.ndarray, np.ndarray]:
    """(N, 8) ATAC and DNase features. zero_spans[i] = list of genomic [a, b) set to 0 before summarising,
    in the assays named in zero_assays only."""
    out = {k: np.zeros((len(reg), 8), np.float32) for k in ("atac", "dnase")}
    for key, path in (("atac", ATAC_BW), ("dnase", DNASE_BW)):
        with pyBigWig.open(str(path)) as bw:
            clens = bw.chroms()
            for i, (c, s, e) in enumerate(zip(reg["chrom"], reg["start"], reg["end"])):
                s, e = int(s), int(e)
                m = (s + e) // 2
                w0, w1 = max(0, m - HALF), min(int(clens[c]), m + HALF)
                vals = np.nan_to_num(bw.values(c, w0, w1, numpy=True), nan=0.0, posinf=0.0, neginf=0.0)
                if zero_spans is not None and key in zero_assays:
                    vals = vals.copy()
                    for a, b in zero_spans[i]:
                        aa, bb = max(a, w0) - w0, min(b, w1) - w0
                        if bb > aa:
                            vals[aa:bb] = 0.0
                out[key][i] = _features(vals, w0, s, e, m)
    return out["atac"], out["dnase"]


def load_adapter(device: torch.device):
    from extraction.chrombert.access_adapter import AccessAdapter
    from ge_gates.data.overlays import access_checkpoint_paths

    paths = access_checkpoint_paths(ACCESS_ID)
    blob = torch.load(paths["ckpt"], map_location="cpu", weights_only=False)
    model = AccessAdapter(in_dim=int(blob["in_dim"]), dim=768, n_heads=4, dropout=0.1)
    model.load_state_dict(blob["model_state"], strict=True)
    return model.to(device).eval(), paths["scalers"]


@torch.no_grad()
def encode(adapter, scalers, C_base: np.ndarray, atac: np.ndarray, dnase: np.ndarray, device, batch: int = 2048):
    """Raw (unscaled-by-gate) access_C for given rows; same transform as access_pipeline.encode_access_C."""
    from extraction.chrombert.access_pipeline import scale_bw_float32_inplace

    xa, xd = scale_bw_float32_inplace(atac, dnase, scalers)
    out = np.zeros((len(C_base), 768), np.float32)
    for s in range(0, len(C_base), batch):
        e = min(s + batch, len(C_base))
        out[s:e] = adapter(torch.from_numpy(np.ascontiguousarray(C_base[s:e], dtype=np.float32)).to(device),
                           torch.from_numpy(xa[s:e]).to(device), torch.from_numpy(xd[s:e]).to(device)).float().cpu().numpy()
    return out
