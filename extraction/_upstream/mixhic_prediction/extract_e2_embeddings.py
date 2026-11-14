#!/usr/bin/env python3
"""Phase E2: extract frozen MIX-HIC epigenomic embeddings (E-I / E-S / E-IS).

Uses official pretrain model + pretrain_dim256.pt. No expression training.
Designed for SLURM GPU execution (ge-arch3d env with CUDA).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
E0_CACHE = REPO / "experiments/mixhic_epigenomic_preprocessing/cache"
OUT_ROOT = REPO / "experiments/mixhic_epigenomic_prediction/E2_embeddings"
MIX_LOOP = REPO / "foundation_tools/MIX-HIC/loop_detection"
DEFAULT_CKPT = MIX_LOOP / "checkpoints/pretrain/pretrain_dim256.pt"

CELLS = (
    ("GM12878", "human", 20609),
    ("K562", "human", 20609),
    ("IMR90", "human", 20609),
    ("ES_E14", "mouse", 24412),
    ("CH12LX", "mouse", 24412),
)

REQUIRED_EPI_PREFIXES = (
    "seq_input_projection.",
    "seq_downsampleTrans.",
    "epi_share_proj.",
    "epi_independent_proj.",
)

ALLOWED_UNEXPECTED_SUBSTRINGS = ("rotary_emb.freqs",)


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def unwrap_state_dict(obj: Any) -> OrderedDict[str, torch.Tensor]:
    if not isinstance(obj, dict) or "model_state_dict" not in obj:
        raise RuntimeError(f"Unrecognized checkpoint structure: keys={list(obj)[:20] if isinstance(obj, dict) else type(obj)}")
    raw = obj["model_state_dict"]
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in raw.items():
        if not torch.is_tensor(v):
            continue
        name = k[7:] if k.startswith("module.") else k
        out[name] = v
    return out


def validate_epi_coverage(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    missing: list[str],
    unexpected: list[str],
) -> dict[str, Any]:
    model_sd = model.state_dict()
    required = sorted(
        k
        for k in state
        if any(k.startswith(p) for p in REQUIRED_EPI_PREFIXES)
        and "rotary_emb.freqs" not in k
    )
    if not required:
        raise RuntimeError("HARD-STOP: checkpoint has no epigenomic encoder / projection keys")

    missing_required = [k for k in required if k not in model_sd]
    if missing_required:
        raise RuntimeError(
            f"HARD-STOP: required epi keys absent from model: {missing_required[:20]}"
        )

    mismatched: list[str] = []
    for k in required:
        if model_sd[k].shape != state[k].shape:
            mismatched.append(f"{k}: model{tuple(model_sd[k].shape)} vs ckpt{tuple(state[k].shape)}")
            continue
        if not torch.equal(model_sd[k].cpu(), state[k].cpu()):
            mismatched.append(k)
    if mismatched:
        raise RuntimeError(
            f"HARD-STOP: required epi tensors not loaded correctly: {mismatched[:20]}"
        )

    bad_missing = [
        k
        for k in missing
        if any(k.startswith(p) for p in REQUIRED_EPI_PREFIXES)
    ]
    if bad_missing:
        raise RuntimeError(f"HARD-STOP: missing required epi keys after load: {bad_missing[:20]}")

    bad_unexpected = [
        k for k in unexpected if not any(s in k for s in ALLOWED_UNEXPECTED_SUBSTRINGS)
    ]
    if bad_unexpected:
        raise RuntimeError(f"HARD-STOP: unexpected keys: {bad_unexpected[:20]}")

    return {
        "n_required_epi_keys": len(required),
        "n_missing_total": len(missing),
        "n_unexpected_total": len(unexpected),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "coverage_ok": True,
        "seq_input_projection_0_weight": list(state["seq_input_projection.0.weight"].shape),
        "epi_share_proj_weight": list(state["epi_share_proj.weight"].shape),
        "epi_independent_proj_weight": list(state["epi_independent_proj.weight"].shape),
    }


def load_frozen_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    sys.path.insert(0, str(MIX_LOOP))
    from Models.LLM_pretrain_100bp_v4 import UformerGraphFuse  # type: ignore

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = unwrap_state_dict(obj)
    model = UformerGraphFuse(
        num_heads=4, embed_dim=256, dropout=0.0, depths=2, mode="pretrain", loss_mode="translation"
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    coverage = validate_epi_coverage(model, state, list(missing), list(unexpected))

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    audit = {
        "checkpoint_path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "file_size_bytes": ckpt_path.stat().st_size,
        "epoch": obj.get("epoch") if isinstance(obj, dict) else None,
        "n_unwrapped_keys": len(state),
        "model_class": "Models.LLM_pretrain_100bp_v4.UformerGraphFuse",
        "model_config": {
            "num_heads": 4,
            "embed_dim": 256,
            "dropout": 0.0,
            "depths": 2,
            "mode": "pretrain",
            "loss_mode": "translation",
            "in_dim": 2,
        },
        "computation_path": (
            "seq_input_projection -> seq_downsampleTrans -> epi_embed; "
            "E-I = L2_normalize(epi_share_proj(epi_embed)); "
            "E-S = L2_normalize(epi_independent_proj(epi_embed)); "
            "E-IS = concat(E-I, E-S) on feature dim; "
            "mean-pool over token dim"
        ),
        **coverage,
    }
    return model, audit


@torch.no_grad()
def forward_epi_batch(model: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, tuple[int, ...]]]:
    """x: (B, 5000, 2) already log2(x+1). Returns pooled E-I, E-S, E-IS."""
    # Do NOT re-log / scale / clip.
    proj = model.seq_input_projection(x)
    epi_embed, _ = model.seq_downsampleTrans(proj)
    ei_tok = F.normalize(model.epi_share_proj(epi_embed), dim=-1)
    es_tok = F.normalize(model.epi_independent_proj(epi_embed), dim=-1)
    eis_tok = torch.cat([ei_tok, es_tok], dim=-1)
    ei = ei_tok.mean(dim=1)
    es = es_tok.mean(dim=1)
    eis = eis_tok.mean(dim=1)
    shapes = {
        "input": tuple(x.shape),
        "after_seq_input_projection": tuple(proj.shape),
        "epi_embed": tuple(epi_embed.shape),
        "E_I_tokens": tuple(ei_tok.shape),
        "E_S_tokens": tuple(es_tok.shape),
        "E_IS_tokens": tuple(eis_tok.shape),
        "E_I_pooled": tuple(ei.shape),
        "E_S_pooled": tuple(es.shape),
        "E_IS_pooled": tuple(eis.shape),
    }
    return ei, es, eis, shapes


def validate_e0_cell(cell: str, expected_n: int) -> dict[str, Any]:
    cell_dir = E0_CACHE / cell
    loci_p = cell_dir / "loci.parquet"
    npz_p = cell_dir / "epi_inputs.npz"
    man_p = cell_dir / "cohort_manifest.json"
    assert loci_p.is_file() and npz_p.is_file() and man_p.is_file()
    loci = pd.read_parquet(loci_p)
    z = np.load(npz_p)
    x = z["epi_input"]
    man = json.loads(man_p.read_text())
    ch = list(z["channel_order"]) if "channel_order" in z.files else man.get("channel_order")
    assert x.shape == (expected_n, 5000, 2), f"{cell} bad shape {x.shape}"
    assert len(loci) == expected_n
    assert list(ch) == ["ATAC", "DNase"], f"{cell} channels {ch}"
    assert man.get("log_transform") == "log2(x+1)"
    assert np.isfinite(x).all()
    return {
        "cell": cell,
        "n": expected_n,
        "shape": list(x.shape),
        "channel_order": list(ch),
        "log_transform": man.get("log_transform"),
        "finite": True,
        "min": float(x.min()),
        "max": float(x.max()),
        "status": "PASS",
    }


def find_duplicate_keys(loci: pd.DataFrame) -> pd.DataFrame:
    keys = loci.assign(gene_locus_key=loci["gene_id"].astype(str) + "|" + loci["locus_id"].astype(str))
    dups = keys[keys["gene_locus_key"].duplicated(keep=False)].copy()
    return dups


def extract_cell(
    model: torch.nn.Module,
    device: torch.device,
    cell: str,
    species: str,
    expected_n: int,
    batch_size: int,
) -> dict[str, Any]:
    e0_info = validate_e0_cell(cell, expected_n)
    loci = pd.read_parquet(E0_CACHE / cell / "loci.parquet")
    x_all = np.load(E0_CACHE / cell / "epi_inputs.npz")["epi_input"].astype(np.float32, copy=False)
    assert x_all.shape[0] == len(loci)

    n = len(loci)
    ei_chunks: list[np.ndarray] = []
    es_chunks: list[np.ndarray] = []
    eis_chunks: list[np.ndarray] = []
    shapes: dict[str, Any] = {}
    shapes_batch: dict[str, Any] | None = None

    t0 = time.time()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = torch.from_numpy(x_all[start:end]).to(device=device, dtype=torch.float32)
        ei, es, eis, shapes = forward_epi_batch(model, batch)
        if shapes_batch is None:
            shapes_batch = dict(shapes)
            print(f"[{cell}] first-batch shapes: {shapes_batch}", flush=True)
        ei_chunks.append(ei.detach().cpu().numpy())
        es_chunks.append(es.detach().cpu().numpy())
        eis_chunks.append(eis.detach().cpu().numpy())
        if (start // batch_size) % 20 == 0:
            print(f"[{cell}] {end}/{n}", flush=True)
    elapsed = time.time() - t0

    ei_out = np.concatenate(ei_chunks, axis=0)
    es_out = np.concatenate(es_chunks, axis=0)
    eis_out = np.concatenate(eis_chunks, axis=0)
    assert ei_out.shape[0] == n and es_out.shape[0] == n and eis_out.shape[0] == n
    assert shapes_batch is not None
    shapes = shapes_batch

    # Numerical QC
    for name, arr in [("E_I", ei_out), ("E_S", es_out), ("E_IS", eis_out)]:
        if not np.isfinite(arr).all():
            raise RuntimeError(f"{cell} {name} has NaN/Inf")
        if np.allclose(arr, arr[0:1], atol=0, rtol=0):
            raise RuntimeError(f"{cell} {name} identical across all genes")

    # Determinism on 3 loci
    smoke_idx = [0, n // 2, n - 1]
    det_ok = True
    det_details = []
    for i in smoke_idx:
        xb = torch.from_numpy(x_all[i : i + 1]).to(device=device, dtype=torch.float32)
        a1, _, _, _ = forward_epi_batch(model, xb)
        a2, _, _, _ = forward_epi_batch(model, xb)
        same = bool(torch.allclose(a1, a2, atol=0, rtol=0))
        det_ok = det_ok and same
        det_details.append({"E0_row_index": i, "identical_repeat": same})

    # Cross-gene diversity
    pair_diff = float(np.linalg.norm(ei_out[0] - ei_out[min(1, n - 1)]))
    diversity_ok = pair_diff > 0

    dups = find_duplicate_keys(loci)
    meta = loci.copy()
    meta["cell_type"] = cell
    meta["E0_row_index"] = np.arange(n, dtype=np.int64)
    meta = meta.rename(columns={"chrom": "chromosome", "tss": "TSS"})
    meta = meta[["E0_row_index", "gene_id", "locus_id", "chromosome", "TSS", "cell_type"]]

    species_dir = OUT_ROOT / species
    species_dir.mkdir(parents=True, exist_ok=True)
    emb_path = species_dir / f"{cell}_embeddings.npz"
    meta_path = species_dir / f"{cell}_meta.parquet"
    qc_path = species_dir / f"{cell}_qc.json"

    np.savez_compressed(
        emb_path,
        E_I=ei_out,
        E_S=es_out,
        E_IS=eis_out,
        E0_row_index=meta["E0_row_index"].to_numpy(),
        gene_id=meta["gene_id"].astype(str).to_numpy(),
        locus_id=meta["locus_id"].astype(str).to_numpy(),
        chromosome=meta["chromosome"].astype(str).to_numpy(),
        TSS=meta["TSS"].to_numpy(),
        cell_type=meta["cell_type"].astype(str).to_numpy(),
    )
    meta.to_parquet(meta_path, index=False)
    if len(dups):
        dups_out = dups.copy()
        dups_out["E0_row_index"] = dups_out.index.astype(int)
        dups_out.to_csv(species_dir / f"{cell}_duplicate_e0_rows.tsv", sep="\t", index=False)

    # Infer dims from actual arrays (do not hardcode blindly in QC)
    actual_dims = {
        "E_I": list(ei_out.shape),
        "E_S": list(es_out.shape),
        "E_IS": list(eis_out.shape),
    }
    # Resize assertion if model dims differ from expected init buffers
    assert ei_out.shape[1] == shapes["E_I_pooled"][1]
    assert es_out.shape[1] == shapes["E_S_pooled"][1]
    assert eis_out.shape[1] == shapes["E_IS_pooled"][1]

    status = "PASS" if (det_ok and diversity_ok and e0_info["status"] == "PASS") else "FAIL"
    qc = {
        "cell": cell,
        "species": species,
        "status": status,
        "e0": e0_info,
        "n_input_loci": n,
        "n_output_embeddings": n,
        "shapes_intermediate": {k: list(v) for k, v in shapes.items()},
        "shapes_cached": actual_dims,
        "n_nan": {
            "E_I": int((~np.isfinite(ei_out)).sum()),
            "E_S": int((~np.isfinite(es_out)).sum()),
            "E_IS": int((~np.isfinite(eis_out)).sum()),
        },
        "n_inf": {
            "E_I": int(np.isinf(ei_out).sum()),
            "E_S": int(np.isinf(es_out).sum()),
            "E_IS": int(np.isinf(eis_out).sum()),
        },
        "deterministic_smoke": {"ok": det_ok, "details": det_details},
        "diversity": {"ok": diversity_ok, "l2_diff_row0_vs_row1": pair_diff},
        "duplicate_e0_gene_locus_rows": int(len(dups)),
        "duplicate_keys": dups["gene_locus_key"].unique().tolist() if len(dups) else [],
        "elapsed_sec": elapsed,
        "batch_size": batch_size,
        "outputs": {"embeddings_npz": str(emb_path), "meta_parquet": str(meta_path)},
        "stats": {
            "E_I_norm_mean": float(np.linalg.norm(ei_out, axis=1).mean()),
            "E_S_norm_mean": float(np.linalg.norm(es_out, axis=1).mean()),
            "E_IS_norm_mean": float(np.linalg.norm(eis_out, axis=1).mean()),
        },
    }
    qc_path.write_text(json.dumps(qc, indent=2) + "\n")
    print(f"[{cell}] DONE status={status} elapsed={elapsed:.1f}s", flush=True)
    return qc


def cross_cell_sanity(results: dict[str, dict]) -> dict[str, Any]:
    """Same genomic locus across human cells should differ when inputs differ."""
    out: dict[str, Any] = {}
    human = ["GM12878", "K562", "IMR90"]
    if not all(c in results and results[c]["status"] == "PASS" for c in human):
        return {"skipped": True}
    embs = {}
    metas = {}
    for c in human:
        p = OUT_ROOT / "human" / f"{c}_embeddings.npz"
        z = np.load(p, allow_pickle=True)
        embs[c] = z["E_I"]
        metas[c] = pd.DataFrame(
            {"gene_id": z["gene_id"].astype(str), "locus_id": z["locus_id"].astype(str)}
        )
    # shared first locus key
    key = (str(metas["GM12878"].iloc[0]["gene_id"]), str(metas["GM12878"].iloc[0]["locus_id"]))
    idxs = {}
    for c in human:
        m = metas[c]
        hit = m[(m.gene_id == key[0]) & (m.locus_id == key[1])]
        idxs[c] = int(hit.index[0]) if len(hit) else 0
    pairs = {}
    for a, b in [("GM12878", "K562"), ("GM12878", "IMR90"), ("K562", "IMR90")]:
        va, vb = embs[a][idxs[a]], embs[b][idxs[b]]
        identical = bool(np.allclose(va, vb, atol=0, rtol=0))
        corr = float(np.corrcoef(va, vb)[0, 1])
        pairs[f"{a}_vs_{b}"] = {
            "locus": f"{key[0]}|{key[1]}",
            "identical": identical,
            "corr": corr,
            "l2_diff": float(np.linalg.norm(va - vb)),
        }
    mouse = ["ES_E14", "CH12LX"]
    mouse_pairs = {}
    if all(c in results and results[c]["status"] == "PASS" for c in mouse):
        me = {}
        mm = {}
        for c in mouse:
            z = np.load(OUT_ROOT / "mouse" / f"{c}_embeddings.npz", allow_pickle=True)
            me[c] = z["E_I"]
            mm[c] = pd.DataFrame(
                {"gene_id": z["gene_id"].astype(str), "locus_id": z["locus_id"].astype(str)}
            )
        mkey = (str(mm["ES_E14"].iloc[0]["gene_id"]), str(mm["ES_E14"].iloc[0]["locus_id"]))
        i0 = int(mm["ES_E14"][(mm["ES_E14"].gene_id == mkey[0]) & (mm["ES_E14"].locus_id == mkey[1])].index[0])
        i1 = int(mm["CH12LX"][(mm["CH12LX"].gene_id == mkey[0]) & (mm["CH12LX"].locus_id == mkey[1])].index[0])
        va, vb = me["ES_E14"][i0], me["CH12LX"][i1]
        mouse_pairs["ES_E14_vs_CH12LX"] = {
            "locus": f"{mkey[0]}|{mkey[1]}",
            "identical": bool(np.allclose(va, vb, atol=0, rtol=0)),
            "corr": float(np.corrcoef(va, vb)[0, 1]),
            "l2_diff": float(np.linalg.norm(va - vb)),
        }
    out = {"human_pairs": pairs, "mouse_pairs": mouse_pairs, "ok": all(not v["identical"] for v in pairs.values())}
    return out


def write_report(audit: dict, cells: dict[str, dict], cross: dict, device_info: dict) -> None:
    lines = []
    lines.append("# E2 Embedding Report — Frozen MIX-HIC Epigenomic Embeddings")
    lines.append("")
    lines.append(f"**Experiment root:** `experiments/mixhic_epigenomic_prediction/E2_embeddings/`")
    lines.append(f"**Date:** {time.strftime('%Y-%m-%d')}")
    lines.append("**Hard stop:** no expression predictors / probes / fusion trained.")
    lines.append("")
    lines.append("## 1. Model / checkpoint audit")
    lines.append("")
    lines.append(f"| Item | Value |")
    lines.append(f"|------|-------|")
    lines.append(f"| Checkpoint | `{audit['checkpoint_path']}` |")
    lines.append(f"| SHA256 | `{audit['sha256']}` |")
    lines.append(f"| Size (bytes) | {audit['file_size_bytes']} |")
    lines.append(f"| Epoch | {audit['epoch']} |")
    lines.append(f"| Model | `{audit['model_class']}` |")
    lines.append(f"| Config | `{json.dumps(audit['model_config'])}` |")
    lines.append(f"| Required epi keys loaded | {audit['n_required_epi_keys']} |")
    lines.append(f"| Missing keys (total) | {audit['n_missing_total']} |")
    lines.append(f"| Unexpected keys (total) | {audit['n_unexpected_total']} |")
    lines.append(f"| Coverage | **PASS** |" if audit.get("coverage_ok") else "| Coverage | **FAIL** |")
    lines.append("")
    lines.append("Missing keys (should be empty for epi path):")
    lines.append("```")
    lines.append(json.dumps(audit.get("missing_keys", []), indent=2))
    lines.append("```")
    lines.append("")
    lines.append("Unexpected keys (allowed: `rotary_emb.freqs` buffers only):")
    lines.append("```")
    lines.append(json.dumps(audit.get("unexpected_keys", []), indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## 2. Exact computation path")
    lines.append("")
    lines.append("```")
    lines.append(audit["computation_path"])
    lines.append("```")
    lines.append("")
    lines.append("- Inputs used **as stored** in E0 (`log2(x+1)` already applied).")
    lines.append("- No additional log / scale / clip / normalize on the ATAC+DNase tensor.")
    lines.append("- Token L2-normalization uses `F.normalize(..., dim=-1)` exactly as MIX-HIC.")
    lines.append("- Gene vector = mean over latent-token dimension.")
    lines.append("- All parameters frozen; `model.eval()` + `torch.no_grad()`.")
    lines.append("")
    lines.append("## 3. Intermediate / output shapes (verified)")
    lines.append("")
    # pick first cell shapes
    first = next(iter(cells.values()))
    lines.append("| Tensor | Shape |")
    lines.append("|--------|-------|")
    for k, v in first.get("shapes_intermediate", {}).items():
        lines.append(f"| `{k}` | `{v}` |")
    lines.append("")
    lines.append("## 4. Device / reproducibility")
    lines.append("")
    lines.append(f"- Device: `{device_info}`")
    lines.append(f"- PyTorch: `{torch.__version__}`")
    lines.append(f"- CUDA available: `{torch.cuda.is_available()}`")
    lines.append("")
    lines.append("## 5. Per-cell results")
    lines.append("")
    lines.append("| Cell | Species | N in | N out | E-I | E-S | E-IS | NaN/Inf | Det. | Diversity | Dup rows | Status |")
    lines.append("|------|---------|------|-------|-----|-----|------|---------|------|-----------|----------|--------|")
    for cell, qc in cells.items():
        lines.append(
            f"| {cell} | {qc['species']} | {qc['n_input_loci']} | {qc['n_output_embeddings']} | "
            f"`{qc['shapes_cached']['E_I']}` | `{qc['shapes_cached']['E_S']}` | `{qc['shapes_cached']['E_IS']}` | "
            f"{sum(qc['n_nan'].values())}/{sum(qc['n_inf'].values())} | "
            f"{qc['deterministic_smoke']['ok']} | {qc['diversity']['ok']} | "
            f"{qc['duplicate_e0_gene_locus_rows']} | **{qc['status']}** |"
        )
    lines.append("")
    lines.append("### Duplicate handling")
    lines.append("")
    lines.append("- E0 mouse `Vmn1r216|chr13:4619` exact duplicate rows (if present) are **preserved** with distinct `E0_row_index`.")
    lines.append("- E0 is not modified. Later joins to E1 (which deduped that key) must use `gene_id`+`locus_id` carefully.")
    lines.append("- `Rmrp` receives an embedding (present in E0) even though E1 has no validated target for it.")
    lines.append("")
    lines.append("## 6. Cross-cell sanity")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(cross, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## 7. Final status")
    lines.append("")
    all_pass = all(qc["status"] == "PASS" for qc in cells.values()) and cross.get("ok", True)
    lines.append(f"**Overall: {'PASS' if all_pass else 'FAIL'}**")
    lines.append("")
    lines.append("Next phase (not started): supervised prediction / probes on E2 embeddings + E1 targets.")
    (OUT_ROOT / "E2_EMBEDDING_REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="all", help="GM12878|K562|IMR90|ES_E14|CH12LX|all")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "human").mkdir(exist_ok=True)
    (OUT_ROOT / "mouse").mkdir(exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    device_info = {
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "slurm_job_id": __import__("os").environ.get("SLURM_JOB_ID"),
    }
    print("device_info", device_info, flush=True)

    model, audit = load_frozen_model(args.checkpoint, device)
    (OUT_ROOT / "checkpoint_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("checkpoint audit OK", flush=True)

    selected = CELLS if args.cell == "all" else [c for c in CELLS if c[0] == args.cell]
    if not selected:
        raise SystemExit(f"Unknown cell {args.cell}")

    results: dict[str, dict] = {}
    for cell, species, n in selected:
        results[cell] = extract_cell(model, device, cell, species, n, args.batch_size)

    cross = cross_cell_sanity(results) if args.cell == "all" else {"skipped": True}
    summary = {
        "phase": "E2_embeddings",
        "checkpoint_audit": audit,
        "device": device_info,
        "cells": results,
        "cross_cell_sanity": cross,
        "overall_pass": all(r["status"] == "PASS" for r in results.values())
        and (cross.get("ok", True) if not cross.get("skipped") else True),
    }
    (OUT_ROOT / "E2_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(audit, results, cross, device_info)
    print("OVERALL", "PASS" if summary["overall_pass"] else "FAIL", flush=True)
    if not summary["overall_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
