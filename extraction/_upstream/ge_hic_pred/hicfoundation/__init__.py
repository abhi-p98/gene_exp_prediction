"""HiCFoundation embedding extraction helpers (project wrapper, not vendored repo)."""

from .checkpoint import CHECKPOINT_FILENAME, CHECKPOINT_URL, verify_checkpoint
from .dataset import ChromosomeLocusDataset, collate_locus_batch, make_chromosome_dataloader
from .extract import ProductionExtractor, consolidate_shards, extract_tokens_from_grid, forward_batch
from .inference import (
    extract_central_diagnostics,
    load_pretrained_model,
    run_encoder_grid,
)
from .manifest import build_hicfoundation_manifest, manifest_summary, save_manifest
from .preprocess import (
    compute_genome_total_count,
    extract_tss_window,
    format_model_input,
    load_total_count_cache,
    resolve_locus,
    save_total_count_cache,
)
from .sharding import (
    consolidate_shards_ordered,
    list_completed_chroms,
    shard_is_complete,
    write_shard_atomically,
)
from .sparse_cache import (
    MAX_WINDOW_BINS,
    ChromosomeSparseCache,
    WindowBounds,
    WINDOW_SIZES,
    compute_window_bounds,
    crop_centered_window,
    validate_sparse_cache,
)
from .sharding import (
    consolidate_shards_ordered,
    list_completed_chroms,
    shard_is_complete,
    write_shard_atomically,
)
from .validate import validate_hicfoundation_cache

__all__ = [
    "CHECKPOINT_FILENAME",
    "CHECKPOINT_URL",
    "ChromosomeLocusDataset",
    "ChromosomeSparseCache",
    "MAX_WINDOW_BINS",
    "ProductionExtractor",
    "WINDOW_SIZES",
    "WindowBounds",
    "build_hicfoundation_manifest",
    "collate_locus_batch",
    "compute_genome_total_count",
    "compute_window_bounds",
    "consolidate_shards",
    "crop_centered_window",
    "extract_central_diagnostics",
    "extract_tokens_from_grid",
    "extract_tss_window",
    "format_model_input",
    "forward_batch",
    "load_pretrained_model",
    "load_total_count_cache",
    "make_chromosome_dataloader",
    "manifest_summary",
    "resolve_locus",
    "run_encoder_grid",
    "save_manifest",
    "save_total_count_cache",
    "verify_checkpoint",
]
