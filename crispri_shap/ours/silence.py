"""Build silenced model inputs (v2: both inputs that read ATAC/DNase are silenced).

A silenced span is given in 100 bp bins of the gene's 250 kb E window ([b0, b1) of 2500 bins).
The same span, in genome coordinates [w + 100*b0, w + 100*b1), is zeroed in:
  E: the 250 kb ATAC/DNase window -> E-S encoder -> gate's train-row scaler
  C: the +-5 kb ATAC/DNase summaries the AccessAdapter reads -> adapter(base ChromBERT C) -> gate's scaler
Spans further than ~5 kb from the gene's ChromBERT region cannot change C (the adapter never sees them).
Either assay can also be silenced alone (assays=("atac",) / ("dnase",)) to compare their weight.
H (Hi-C) is unchanged: CRISPRi silences a stretch of DNA, it is not expected to refold it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from access_c import bw_features, encode, load_adapter, regions
from common import STORE, tss_window
from mixhic_epi import embed, load_model, to_model_input


class Silencer:
    def __init__(self, fd, device: torch.device):
        self.fd, self.device = fd, device
        self.mix = load_model(device)
        self.adapter, self.scalers = load_adapter(device)
        self.C_base = np.asarray(np.load(STORE / "human" / "C.npy"), np.float32)  # base ChromBERT (pre-adapter)
        self.st = {k: fd.scaler_stats[k] for k in ("C", "E")}                    # set by scaled_arrays(fd)

    def scale(self, key: str, x: np.ndarray) -> np.ndarray:
        st = self.st[key]
        return ((x - st["mean"]) / st["scale"]).astype(np.float32)

    def inputs(self, rows: np.ndarray, arms: np.ndarray, spans: list[list[tuple[int, int]]],
               assays: tuple[str, ...] = ("atac", "dnase")) -> dict:
        """rows: store row per test; arms: (T, 2500, 2) raw window per test; spans: bin spans per test;
        assays: which signals to zero (both by default; ("atac",) or ("dnase",) silences one assay only,
        in both C and E). Returns raw and gate-scaled C and E for the silenced tests."""
        ch = [i for i, a in enumerate(("atac", "dnase")) if a in assays]
        meta = self.fd.meta.iloc[rows].reset_index(drop=True)
        X = arms.copy()
        gspans = []
        for t, sp in enumerate(spans):
            w = tss_window(int(meta["tss"].iat[t]))[1]
            gspans.append([(w + 100 * b0, w + 100 * b1) for b0, b1 in sp])
            for b0, b1 in sp:
                X[t, b0:b1, ch] = 0.0
        E_raw = embed(self.mix, to_model_input(X), self.device)
        a, d = bw_features(regions(meta), zero_spans=gspans, zero_assays=tuple(assays))
        C_raw = encode(self.adapter, self.scalers, self.C_base[rows], a, d, self.device)
        return {"E_raw": E_raw, "C_raw": C_raw, "E": self.scale("E", E_raw), "C": self.scale("C", C_raw),
                "atac_feats": a, "dnase_feats": d}

    def baseline_check(self, rows: np.ndarray, arms: np.ndarray) -> dict:
        """Unsilenced recompute must equal the overlays the gates were trained on."""
        b = self.inputs(rows, arms, [[] for _ in rows])
        E_ov = np.asarray(self.fd._store["E"], np.float32)[rows]
        C_ov = np.asarray(self.fd._store["C"], np.float32)[rows]
        return {"E_recompute_max_abs_diff": float(np.abs(b["E_raw"] - E_ov).max()),
                "C_recompute_max_abs_diff": float(np.abs(b["C_raw"] - C_ov).max()),
                "E_typical_abs": float(np.abs(E_ov).mean()), "C_typical_abs": float(np.abs(C_ov).mean())}


def predict_all(models, trained_units, make_model, predict, base: dict, variants: dict, device) -> pd.DataFrame:
    """Every model x seed predicts the baseline and each variant (dict name -> input arrays, same rows)."""
    idx = np.arange(len(next(iter(base.values()))))
    frames = []
    for m in models:
        for seed, ckpt in trained_units(m):
            net = make_model(m, seed)
            net.load_state_dict(torch.load(ckpt, map_location="cpu"))
            net.to(device).eval()
            f = {"model": m, "seed": seed, "pred_base": predict(net, m, base, idx, device)}
            for k, v in variants.items():
                f[f"pred_{k}"] = predict(net, m, v, idx, device)
            frames.append(pd.DataFrame({**f, "test": idx}))
    return pd.concat(frames, ignore_index=True)
