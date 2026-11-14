"""HiCFoundation bulk extraction: sparse cache → encoder → compact token cache."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from ge_hic_pred.constants import REPO_ROOT
from ge_hic_pred.hicfoundation.checkpoint import DEFAULT_CHECKPOINT, sha256_file
from ge_hic_pred.hicfoundation.dataset import (
    collate_locus_batch,
    iter_chromosomes,
    make_chromosome_dataloader,
)
from ge_hic_pred.hicfoundation.inference import load_pretrained_model
from ge_hic_pred.hicfoundation.depth_control import CountMode, resolve_total_count
from ge_hic_pred.hicfoundation.preprocess import condition_hic_path, load_total_count_cache
from ge_hic_pred.hicfoundation.sharding import (
    consolidate_shards_ordered,
    list_completed_chroms,
    shard_is_complete,
    write_shard_atomically,
)
from ge_hic_pred.hicfoundation.sparse_cache import (
    MAX_WINDOW_BINS,
    WINDOW_SIZES,
    ChromosomeSparseCache,
)

PATCH_SIZE = 16


def empty_window_placeholder(
    grid_tokens: int,
    dtype: torch.dtype = torch.float16,
) -> dict[str, torch.Tensor]:
    """
    Placeholder for windows with no observed contacts.

    Native HiCFoundation ``format_input`` divides by zero in ``convert_rgb`` when
    ``max(input)==0``. Pretrain datasets skip patches with ``max_value < 0.01``.
    Production stores explicit NaN embeddings plus ``embedding_status`` metadata;
    these loci must be masked during training — not treated as real structure.
    """
    return {
        "central_row": torch.full((grid_tokens, 1024), float("nan"), dtype=dtype),
        "central_patch": torch.full((1024,), float("nan"), dtype=dtype),
    }


# Backward-compatible alias for diagnostics scripts.
zero_window_embeddings = empty_window_placeholder


def _model_forward(
    model: torch.nn.Module,
    inp: torch.Tensor,
    total_count: float,
    device: torch.device,
    use_bf16: bool,
) -> torch.Tensor:
    tc = torch.full((inp.shape[0],), float(total_count), dtype=torch.float32, device=device)
    if use_bf16 and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(inp, tc)[0].float().cpu()
    return model(inp, tc)[0].cpu()


def extract_tokens_from_grid(
    grid: torch.Tensor,
    meta: list[dict[str, Any]],
) -> dict[str, torch.Tensor]:
    """Retain central-row tokens and central patch only (no full grid storage)."""
    if grid.ndim == 3:
        grid = grid.unsqueeze(0)
    out_central_row = []
    out_central_patch = []
    for i in range(grid.shape[0]):
        pr = meta[i]["tss_patch"]["row"]
        pc = meta[i]["tss_patch"]["col"]
        out_central_row.append(grid[i, pr, :, :])
        out_central_patch.append(grid[i, pr, pc, :])
    return {
        "central_row": torch.stack(out_central_row, dim=0),
        "central_patch": torch.stack(out_central_patch, dim=0),
    }


@torch.inference_mode()
def forward_batch(
    model: torch.nn.Module,
    batch: dict[str, Any],
    total_count: float | None,
    device: torch.device,
    use_bf16: bool = True,
    timings: dict[str, float] | None = None,
    count_mode: CountMode | str = CountMode.NATIVE,
    condition: str | None = None,
    grid_tokens: int | None = None,
) -> list[dict[str, Any]]:
    empty_indices = set(batch.get("empty_indices", []))
    nonempty_indices = batch.get("nonempty_indices", list(range(len(batch["locus_id"]))))
    model_outputs: dict[int, dict[str, torch.Tensor]] = {}

    if batch.get("input") is not None and len(nonempty_indices) > 0:
        t0 = time.perf_counter()
        inp = batch["input"].to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        h2d = time.perf_counter() - t0

        if condition is not None:
            total_count = resolve_total_count(condition, count_mode)["used_total_count"]
        elif total_count is None:
            raise ValueError("total_count or condition required")
        assert total_count is not None
        t1 = time.perf_counter()
        grids = _model_forward(model, inp, float(total_count), device, use_bf16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd = time.perf_counter() - t1

        if timings is not None:
            timings["h2d_sec"] = timings.get("h2d_sec", 0.0) + h2d
            timings["forward_sec"] = timings.get("forward_sec", 0.0) + fwd

        nonempty_meta = [batch["meta"][i] for i in nonempty_indices]
        tokens = extract_tokens_from_grid(grids, nonempty_meta)
        for j, idx in enumerate(nonempty_indices):
            cr = tokens["central_row"][j]
            cp = tokens["central_patch"][j]
            meta_j = batch["meta"][idx]
            finite = torch.isfinite(cr).all() and torch.isfinite(cp).all()
            inference_dtype = "bf16" if use_bf16 and device.type == "cuda" else "fp32"
            if not finite and use_bf16 and device.type == "cuda":
                single_inp = inp[j : j + 1]
                grids_fp32 = _model_forward(model, single_inp, float(total_count), device, use_bf16=False)
                tok_fp32 = extract_tokens_from_grid(grids_fp32, [meta_j])
                cr = tok_fp32["central_row"][0]
                cp = tok_fp32["central_patch"][0]
                finite = torch.isfinite(cr).all() and torch.isfinite(cp).all()
                inference_dtype = "fp32_fallback"
            if not finite:
                raise RuntimeError(
                    f"Non-finite encoder output for locus {batch['locus_id'][idx]} "
                    f"after BF16 and FP32 inference"
                )
            meta_j = {
                **meta_j,
                "embedding_status": "encoded",
                "inference_dtype": inference_dtype,
            }
            batch["meta"][idx] = meta_j
            model_outputs[idx] = {
                "central_row": cr.to(torch.float16),
                "central_patch": cp.to(torch.float16),
            }

    gt = grid_tokens
    if gt is None and model_outputs:
        sample = next(iter(model_outputs.values()))
        gt = sample["central_row"].shape[0]
    if gt is None:
        raise ValueError("grid_tokens required when batch has only empty windows")

    results = []
    for i in range(len(batch["locus_id"])):
        if i in empty_indices:
            meta_i = {
                **batch["meta"][i],
                "embedding_status": "empty_window_no_encoder",
                "fallback_reason": "no_contacts_in_sparse_window",
                "inference_dtype": None,
            }
            toks = empty_window_placeholder(gt)
        else:
            meta_i = batch["meta"][i]
            toks = model_outputs[i]
        results.append(
            {
                "locus_id": batch["locus_id"][i],
                "chrom": batch["chrom"][i],
                "bin5": int(batch["bin5"][i]),
                "central_row": toks["central_row"],
                "central_patch": toks["central_patch"],
                "bounds": meta_i,
            }
        )
    return results


def _run_config_meta(
    condition: str,
    window_bins: int,
    source_bins: int,
    checkpoint: Path | None,
    batch_size: int,
    num_workers: int,
    count_mode: CountMode | str = CountMode.NATIVE,
) -> dict[str, Any]:
    ckpt = checkpoint or DEFAULT_CHECKPOINT
    depth = resolve_total_count(condition, count_mode)
    return {
        "condition": condition,
        "window_bins": window_bins,
        "source_bins": source_bins,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt) if ckpt.is_file() else None,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "native_total_count": depth["native_total_count"],
        "count_mode": depth["count_mode"],
        "used_total_count": depth["used_total_count"],
        "used_log10_total_count": depth["used_log10_total_count"],
        "storage_dtype": "float16",
    }


class ProductionExtractor:
    """Chromosome-sharded sparse-cache extraction with atomic resume."""

    def __init__(
        self,
        condition: str,
        window_bins: int = 240,
        source_bins: int | None = None,
        checkpoint: Path | None = None,
        device: str | torch.device = "cuda:0",
        use_bf16: bool = True,
        batch_size: int = 8,
        num_workers: int = 0,
        prefetch_factor: int | None = 2,
        persistent_workers: bool | None = None,
        count_mode: CountMode | str = CountMode.NATIVE,
        output_suffix: str | None = None,
        hic_path: Path | None = None,
        total_count: float | None = None,
        out_dir: Path | None = None,
    ):
        if window_bins not in WINDOW_SIZES:
            raise ValueError(f"window_bins must be one of {WINDOW_SIZES}")
        self.condition = condition
        self.window_bins = window_bins
        self.source_bins = source_bins or window_bins
        self.hic_path = Path(hic_path) if hic_path is not None else condition_hic_path(condition)
        self.device = torch.device(device)
        self.use_bf16 = use_bf16
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.checkpoint = checkpoint
        self.count_mode = count_mode
        self.output_suffix = output_suffix
        self._out_dir_override = Path(out_dir) if out_dir is not None else None
        if total_count is not None:
            self.total_count = float(total_count)
        else:
            self.total_count = load_total_count_cache(condition)
            if self.total_count is None:
                raise ValueError(f"total_count not cached for {condition}")
        self.cache: ChromosomeSparseCache | None = None
        self.model: torch.nn.Module | None = None
        self.grid_tokens = window_bins // PATCH_SIZE

    @property
    def out_dir(self) -> Path:
        if self._out_dir_override is not None:
            return self._out_dir_override
        suffix = self.output_suffix or f"w{self.window_bins}"
        return REPO_ROOT / "cache" / "hicfoundation" / self.condition / suffix

    def setup(self) -> None:
        self.cache = ChromosomeSparseCache.open(self.hic_path, self.condition)
        self.model = load_pretrained_model(
            self.checkpoint, window_bins=self.window_bins, device=self.device
        )
        self.model.eval()

    def run(
        self,
        manifest: pd.DataFrame,
        max_loci: int | None = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        if self.cache is None or self.model is None:
            self.setup()

        mdf = manifest.copy()
        if max_loci is not None:
            mdf = mdf.head(max_loci)

        run_config = _run_config_meta(
            self.condition,
            self.window_bins,
            self.source_bins,
            self.checkpoint,
            self.batch_size,
            self.num_workers,
            count_mode=self.count_mode,
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")

        completed = list_completed_chroms(self.out_dir) if resume else set()
        t0 = time.perf_counter()
        n_written = 0
        chrom_timings: dict[str, float] = {}

        assert self.cache is not None and self.model is not None
        for chrom in iter_chromosomes(mdf):
            sub = mdf[mdf["chr"] == chrom].sort_values("bin5").reset_index(drop=True)
            if sub.empty:
                continue
            expected_ids = sub["locus_id"].tolist()
            if resume and shard_is_complete(self.out_dir, chrom, expected_ids, self.grid_tokens):
                continue

            self.cache.load_chromosome(chrom)
            loader = make_chromosome_dataloader(
                sub,
                self.cache,
                chrom,
                self.window_bins,
                source_bins=self.source_bins,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                prefetch_factor=self.prefetch_factor,
                persistent_workers=self.persistent_workers,
            )
            chrom_rows: list[dict[str, Any]] = []
            ct0 = time.perf_counter()
            for batch in loader:
                outs = forward_batch(
                    self.model,
                    batch,
                    self.total_count,
                    self.device,
                    self.use_bf16,
                    count_mode=self.count_mode,
                    condition=self.condition,
                    grid_tokens=self.grid_tokens,
                )
                chrom_rows.extend(outs)
            chrom_timings[chrom] = time.perf_counter() - ct0

            payload = {
                "locus_ids": [r["locus_id"] for r in chrom_rows],
                "central_row": torch.stack([r["central_row"] for r in chrom_rows], dim=0),
                "central_patch": torch.stack([r["central_patch"] for r in chrom_rows], dim=0),
                "bounds": [r["bounds"] for r in chrom_rows],
            }
            write_shard_atomically(
                self.out_dir,
                chrom,
                payload,
                meta={**run_config, "n_loci": len(chrom_rows)},
            )
            n_written += len(chrom_rows)
            self.cache.unload_chromosome(chrom)

        meta = {
            **run_config,
            "n_loci_written_this_run": n_written,
            "n_chromosomes_completed": len(list_completed_chroms(self.out_dir)),
            "wall_sec": time.perf_counter() - t0,
            "chrom_timings_sec": chrom_timings,
            "dtype": "float16",
        }
        (self.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta


def consolidate_shards(
    out_dir: Path,
    manifest: pd.DataFrame | None = None,
    window_bins: int = 240,
) -> dict[str, Any]:
    """Merge chromosome shards in manifest order."""
    if manifest is None:
        raise ValueError("manifest required for ordered consolidation")
    run_config = {}
    cfg_path = out_dir / "run_config.json"
    if cfg_path.is_file():
        run_config = json.loads(cfg_path.read_text())
    return consolidate_shards_ordered(out_dir, manifest, window_bins, run_config)
