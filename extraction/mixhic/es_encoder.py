"""MIX-HIC epigenomic (E-S) encoder with batch_first=True Transformer layers.

Self-contained E-S path. Input [B, 5000, 2] (ATAC, DNase; log2(x+1) applied).
Output E-S [B, 1024] after L2-norm over features and mean-pool over tokens.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class Downsample1D(nn.Module):
    def __init__(self, in_channel: int, out_channel: int, kernel_size: int = 4, stride: int = 2, padding: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, padding=padding),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        out = self.conv(x)
        return out.transpose(1, 2)


class Pooling1DEncoder(nn.Module):
    """Conv + BN + MaxPool stack matching the MIX-HIC Pooling1DEncoder."""

    def __init__(self, embed_dim: int = 64, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding="same")
        self.bn1 = nn.BatchNorm1d(embed_dim)
        self.pool1 = nn.MaxPool1d(2)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding="same")
        self.bn2 = nn.BatchNorm1d(embed_dim)
        self.pool2 = nn.MaxPool1d(5)
        self.dropout2 = nn.Dropout(dropout)

        self.conv3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding="same")
        self.bn3 = nn.BatchNorm1d(embed_dim)
        self.pool3 = nn.MaxPool1d(5)
        self.dropout3 = nn.Dropout(dropout)

        self.conv4 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding="same")
        self.bn4 = nn.BatchNorm1d(embed_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        x = rearrange(seq, "b l c -> b c l")
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        x = F.relu(self.bn4(self.conv4(x)))
        return rearrange(x, "b c l -> b l c")


def _make_transformer_encoder(
    d_model: int,
    nhead: int,
    dim_feedforward: int,
    dropout: float,
    depth: int,
) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="relu",
        batch_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=depth)


def _layer_batch_first(module: nn.TransformerEncoderLayer) -> bool:
    if hasattr(module, "batch_first"):
        return bool(module.batch_first)
    attn = getattr(module, "self_attn", None)
    if attn is not None and hasattr(attn, "batch_first"):
        return bool(attn.batch_first)
    return False


class Downsampling1DTransformer(nn.Module):
    """1D downsampling Transformer; all encoder stages use batch_first=True."""

    def __init__(
        self,
        embed_dim: int = 64,
        dropout: float = 0.0,
        num_heads: int = 4,
        depth: int = 2,
        seq_len: int = 100,
    ):
        super().__init__()
        del seq_len
        self.pooling_encoder = Pooling1DEncoder(embed_dim=embed_dim, dropout=dropout)

        self.seq_encoder_0 = _make_transformer_encoder(embed_dim, num_heads, embed_dim * 2, dropout, depth)
        self.layer_norm0 = nn.LayerNorm(embed_dim)
        self.dowsample_0 = Downsample1D(embed_dim, embed_dim * 2)

        self.seq_encoder_1 = _make_transformer_encoder(embed_dim * 2, num_heads, embed_dim * 4, dropout, depth)
        self.layer_norm1 = nn.LayerNorm(embed_dim * 2)
        self.dowsample_1 = Downsample1D(embed_dim * 2, embed_dim * 4)

        self.seq_encoder_2 = _make_transformer_encoder(embed_dim * 4, num_heads, embed_dim * 8, dropout, depth)
        self.layer_norm2 = nn.LayerNorm(embed_dim * 4)
        self.dowsample_2 = Downsample1D(embed_dim * 4, embed_dim * 8)

        self.bottleneck = _make_transformer_encoder(embed_dim * 8, num_heads, embed_dim * 16, dropout, depth)

    def forward(self, seq: torch.Tensor):
        pool_seq = self.pooling_encoder(seq)
        encode0 = self.seq_encoder_0(pool_seq)
        down0 = self.dowsample_0(encode0)

        encode1 = self.seq_encoder_1(down0)
        down1 = self.dowsample_1(encode1)

        encode2 = self.seq_encoder_2(down1)
        down2 = self.dowsample_2(encode2)

        bottle = self.bottleneck(down2)
        return bottle, (encode2, encode1, encode0)


class ESEncoder(nn.Module):
    """E-S (and E-I / E-IS) inference module."""

    EPI_PREFIXES = (
        "seq_input_projection.",
        "seq_downsampleTrans.",
        "epi_share_proj.",
        "epi_independent_proj.",
    )

    def __init__(
        self,
        num_heads: int = 4,
        embed_dim: int = 256,
        dropout: float = 0.0,
        depths: int = 2,
        in_dim: int = 2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_input_projection = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.seq_downsampleTrans = Downsampling1DTransformer(
            embed_dim=embed_dim, dropout=dropout, num_heads=num_heads, depth=depths
        )
        self.epi_share_proj = nn.Linear(embed_dim * 8, embed_dim * 4)
        self.epi_independent_proj = nn.Linear(embed_dim * 8, embed_dim * 4)

    def forward_tokens(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1:] != (5000, 2):
            raise ValueError(f"Expected (B, 5000, 2), got {tuple(x.shape)}")
        proj = self.seq_input_projection(x)
        epi_embed, skips = self.seq_downsampleTrans(proj)
        ei_tok = F.normalize(self.epi_share_proj(epi_embed), dim=-1)
        es_tok = F.normalize(self.epi_independent_proj(epi_embed), dim=-1)
        eis_tok = torch.cat([ei_tok, es_tok], dim=-1)
        return {
            "proj": proj,
            "epi_embed": epi_embed,
            "encode2": skips[0],
            "encode1": skips[1],
            "encode0": skips[2],
            "E_I_tokens": ei_tok,
            "E_S_tokens": es_tok,
            "E_IS_tokens": eis_tok,
            "E_I": ei_tok.mean(dim=1),
            "E_S": es_tok.mean(dim=1),
            "E_IS": eis_tok.mean(dim=1),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_tokens(x)["E_S"]

    def encode_epi(self, graph_data: torch.Tensor) -> dict[str, torch.Tensor]:
        """API parity with full Uformer encode_epi used during extraction."""
        out = self.forward_tokens(graph_data)
        return {
            "epi_embed": out["epi_embed"],
            "E_I": out["E_I"],
            "E_S": out["E_S"],
            "E_IS": out["E_IS"],
        }

    def load_epi_weights(
        self, state_dict: dict[str, torch.Tensor], *, strict: bool = True
    ) -> tuple[list[str], list[str]]:
        filtered = {
            k: v
            for k, v in state_dict.items()
            if any(k.startswith(p) for p in self.EPI_PREFIXES) and "rotary_emb.freqs" not in k
        }
        return self.load_state_dict(filtered, strict=strict)

    def architecture_audit(self) -> dict[str, Any]:
        layers = []
        for name, module in self.named_modules():
            if isinstance(module, nn.TransformerEncoderLayer):
                layers.append(
                    {
                        "name": name,
                        "batch_first": _layer_batch_first(module),
                        "d_model": module.self_attn.embed_dim,
                        "nhead": module.self_attn.num_heads,
                    }
                )
        return {
            "batch_first": True,
            "input_contract": "[B, 5000, 2]",
            "output_contract_E_S": "[B, 1024]",
            "transformer_layers": layers,
            "all_batch_first_true": all(x["batch_first"] for x in layers),
        }


def load_es_encoder_checkpoint(
    checkpoint: str | Any,
    *,
    device: torch.device | str | None = None,
    num_heads: int = 4,
    embed_dim: int = 256,
    dropout: float = 0.0,
    depths: int = 2,
) -> tuple[ESEncoder, dict[str, Any]]:
    """Load project-trained E-S weights (full Uformer or epi-only state dict)."""
    from pathlib import Path

    path = Path(checkpoint)
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    if isinstance(blob, dict) and "model_state_dict" in blob:
        state = blob["model_state_dict"]
        meta = {k: blob.get(k) for k in ("epoch", "meta", "best_val") if k in blob}
    elif isinstance(blob, dict) and "model_state" in blob:
        state = blob["model_state"]
        meta = {k: blob.get(k) for k in ("epoch", "meta") if k in blob}
    elif isinstance(blob, dict):
        state = blob
        meta = {}
    else:
        raise RuntimeError(f"Unrecognized checkpoint structure: {path}")

    model = ESEncoder(num_heads=num_heads, embed_dim=embed_dim, dropout=dropout, depths=depths)
    # Filter to epi keys first so map-branch tensors in a full Uformer ckpt are ignored.
    missing, unexpected = model.load_epi_weights(state, strict=False)
    if missing:
        raise RuntimeError(f"Missing epi keys in {path}: {missing[:20]}")
    # Require every epi parameter to have been present in the checkpoint.
    epi_keys = [
        k
        for k in model.state_dict()
        if any(k.startswith(p) for p in ESEncoder.EPI_PREFIXES)
    ]
    loaded = {
        k
        for k in state
        if any(k.startswith(p) for p in ESEncoder.EPI_PREFIXES) and "rotary_emb.freqs" not in k
    }
    absent = [k for k in epi_keys if k not in loaded]
    if absent:
        raise RuntimeError(f"Checkpoint lacks required epi tensors: {absent[:20]}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    meta = dict(meta)
    meta["checkpoint"] = str(path)
    meta["missing"] = list(missing)
    meta["unexpected_ignored"] = list(unexpected)
    return model, meta
