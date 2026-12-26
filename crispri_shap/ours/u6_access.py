"""Step u6: AccessAdapter for the 3-cell v3 panel -> access_C overlay (E01_human_chrom_rebuilt/all).

This is the AccessAdapter fit. Two things about it are worth knowing:

1. THE REFERENCE BUILD. The fit cross-checks its K562 rows against an earlier build. It must be
   the k562_v3 build, which used this same TSS manifest and the same K562 bigWigs. An older build
   on the gene-level TSS shares only part of this gene list, so the lookup raises KeyError.

2. RESUME. The bigWig extraction is the slow part and it had already finished when the check failed,
   so the saved npz is reused if present. Delete it to force a rebuild.

Everything else -- the 1 kb region, the upstream _extract_one_bw extractor, the upstream
fit_access_models.py and encode_access_C.py -- is unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import _shim  # noqa: E402,F401  (torch._six for timm 0.3.2)
from ge_gates.paths import get_paths, resolve_path  # noqa: E402

EXP, FOLD = "E01_human_chrom_rebuilt", "all"
REFERENCE = ROOT / "extraction_work" / "k562_v3" / "bw_features" / "human_bw_features.npz"


def main() -> None:
    cfg = get_paths(reload=True)
    from extraction.chrombert.access_pipeline import FEATURE_NAMES
    from extraction.chrombert.extract_bw_features import _extract_one_bw

    meta = pd.read_parquet(resolve_path(cfg["feature_store"]) / "human" / "meta.parquet")
    s = (meta.tss.to_numpy(np.int64) // 1000) * 1000      # gene's ChromBERT 1 kb region
    out = resolve_path(cfg["extraction"]["chrombert"]["bw_features"]) / "human_bw_features.npz"

    if out.is_file():
        z = np.load(out, allow_pickle=True)
        assert (z["gene_id"].astype(str) == meta.gene_id.astype(str).to_numpy()).all(), "npz gene order"
        assert (z["biosample"].astype(str) == meta.biosample.astype(str).to_numpy()).all(), "npz cell order"
        atac, dnase = z["atac"], z["dnase"]
        print(f"reusing {out} ({atac.shape})", flush=True)
    else:
        atac = np.zeros((len(meta), len(FEATURE_NAMES)), np.float32)
        dnase = np.zeros_like(atac)
        for cell, idx in meta.groupby("biosample", sort=False).indices.items():
            tr = cfg["extraction"]["mixhic"]["tracks"][cell]
            args = (meta.chromosome.astype(str).to_numpy()[idx], s[idx], s[idx] + 1000)
            atac[idx] = _extract_one_bw(("human", cell, "atac", str(resolve_path(tr["atac"])), *args))[3]
            dnase[idx] = _extract_one_bw(("human", cell, "dnase", str(resolve_path(tr["dnase"])), *args))[3]
            print(cell, "bw features", len(idx), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out, atac=atac, dnase=dnase, feature_names=np.array(FEATURE_NAMES, dtype="U"),
            row=meta.row.to_numpy(np.int64), biosample=meta.biosample.astype(str).to_numpy().astype("U"),
            chromosome=meta.chromosome.astype(str).to_numpy().astype("U"),
            gene_id=meta.gene_id.astype(str).to_numpy().astype("U"),
            cb_gene_index=meta.cb_gene_index.to_numpy(np.int64))

    # K562 rows must reproduce the k562_v3 build: same TSS manifest, same bigWigs, same 1 kb regions.
    k = np.load(REFERENCE, allow_pickle=True)
    kk = pd.Series(np.arange(len(k["gene_id"])), index=k["gene_id"].astype(str))
    ki = meta.index[meta.biosample == "K562"].to_numpy()
    want = meta.gene_id.to_numpy()[ki]
    miss = ~pd.Index(want).isin(kk.index)
    assert not miss.any(), f"{int(miss.sum())} K562 genes absent from {REFERENCE}"
    j = kk.loc[want].to_numpy()
    diff = float(max(np.abs(atac[ki] - k["atac"][j]).max(), np.abs(dnase[ki] - k["dnase"][j]).max()))
    print(f"K562 rows vs k562_v3 build ({len(want)} genes), max diff: {diff}", flush=True)
    assert diff < 1e-5

    from extraction.chrombert import encode_access_C, fit_access_models
    fit_access_models.main(["--experiment", EXP, "--fold", FOLD])
    encode_access_C.main(["--experiment", EXP, "--fold", FOLD])
    from ge_gates.data.overlays import load_access_C
    C, _ = load_access_C(EXP, FOLD)
    print(json.dumps({"access_C_shape": list(C.shape), "finite": bool(np.isfinite(C).all())}))


if __name__ == "__main__":
    main()
