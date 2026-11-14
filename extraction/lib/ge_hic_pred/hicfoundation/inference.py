"""HiCFoundation model loading and encoder-grid inference."""

from __future__ import annotations

import collections.abc
import sys
from pathlib import Path
from typing import Any

import torch

from ge_hic_pred.constants import REPO_ROOT
from ge_hic_pred.hicfoundation.checkpoint import DEFAULT_CHECKPOINT
from ge_hic_pred.hicfoundation.depth_control import CountMode, resolve_total_count

try:
    from extraction.config import foundation_tools_root

    HICF_ROOT = foundation_tools_root() / "HiCFoundation"
except Exception:
    HICF_ROOT = REPO_ROOT / "foundation_tools" / "HiCFoundation"


def _apply_torch_compat() -> None:
    """timm 0.3.2 expects torch._six module (removed in PyTorch 2.x)."""
    if "torch._six" not in sys.modules:
        import collections.abc
        import types

        six = types.ModuleType("torch._six")
        six.container_abcs = collections.abc
        sys.modules["torch._six"] = six


def _hicf_import():
    _apply_torch_compat()
    if str(HICF_ROOT) not in sys.path:
        sys.path.insert(0, str(HICF_ROOT))


def load_pretrained_model(
    checkpoint: Path | None = None,
    window_bins: int = 240,
    task: int = 6,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Load Task-6 HiCFoundation model (encoder grid output, pre-pooling)."""
    _hicf_import()
    from inference.load_model import load_model

    ckpt = checkpoint or DEFAULT_CHECKPOINT
    model = load_model(str(ckpt), window_bins, window_bins, task=task)
    model.to(device)
    model.eval()
    return model


def run_encoder_grid(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    total_count: float | None = None,
    device: str | torch.device = "cuda",
    *,
    condition: str | None = None,
    count_mode: CountMode | str = CountMode.NATIVE,
) -> torch.Tensor:
    """Run Task-6 forward; returns encoder grid (1, H_p, W_p, 1024)."""
    if total_count is None:
        if condition is None:
            raise ValueError("Provide total_count or condition for depth resolution")
        resolved = resolve_total_count(condition, count_mode)
        total_count = resolved["used_total_count"]
    tc = torch.tensor([total_count], dtype=torch.float32, device=device)
    inp = tensor.unsqueeze(0).to(device)
    with torch.inference_mode():
        emb_list = model(inp, tc)
    return emb_list[0].detach().cpu()


def extract_central_diagnostics(grid: torch.Tensor) -> dict[str, Any]:
    """
    Extract central patch, central row, and diagnostic means from encoder grid.

    grid shape: (1, H_p, W_p, 1024)
    """
    if grid.ndim != 4:
        raise ValueError(f"Expected 4D grid, got {grid.shape}")

    _, h_p, w_p, dim = grid.shape
    center_r, center_c = h_p // 2, w_p // 2
    central_patch = grid[0, center_r, center_c, :]
    central_row = grid[0, center_r, :, :]
    central_row_mean = central_row.mean(dim=0)
    grid_mean = grid[0].mean(dim=(0, 1))

    return {
        "encoder_grid_shape": list(grid.shape),
        "central_patch_index": [center_r, center_c],
        "central_patch_shape": list(central_patch.shape),
        "central_row_shape": list(central_row.shape),
        "central_row_mean_shape": list(central_row_mean.shape),
        "grid_mean_shape": list(grid_mean.shape),
        "central_patch_norm": float(central_patch.norm()),
        "central_row_mean_norm": float(central_row_mean.norm()),
        "grid_mean_norm": float(grid_mean.norm()),
        "has_nan": bool(torch.isnan(grid).any()),
        "has_inf": bool(torch.isinf(grid).any()),
        "embed_dim": dim,
    }
