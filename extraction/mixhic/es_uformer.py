"""Multimodal Uformer for E-S pretraining (epi batch_first=True).

Map / 2D branch is imported from the official MIX-HIC package under
``foundation_tools/MIX-HIC/loop_detection``. The epigenomic 1D Transformer
uses the same batch_first layout as ``es_encoder.ESEncoder``.

Important: do **not** load the official NeurIPS MIX-HIC pretrained weights into
this module and claim equivalence — the epi Transformer layout differs. Train
this model from random init with the project multimodal schedule, then extract
E-S with ``ESEncoder.load_epi_weights``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from extraction.config import foundation_tools_root
from extraction.mixhic.es_encoder import Downsampling1DTransformer, _layer_batch_first


def _ensure_mixhic_on_path() -> Path:
    loop = foundation_tools_root() / "MIX-HIC" / "loop_detection"
    if not loop.is_dir():
        raise FileNotFoundError(
            f"MIX-HIC loop_detection package required for E-S pretrain map branch: {loop}"
        )
    path = str(loop)
    if path not in sys.path:
        sys.path.insert(0, path)
    return loop


def _import_map_components():
    _ensure_mixhic_on_path()
    from Models.LLM_pretrain_100bp_v4 import (  # type: ignore
        Downsampling2DTransformer,
        ImageToPatches,
    )
    from Models.uformer_utils import trunc_normal_  # type: ignore

    return ImageToPatches, Downsampling2DTransformer, trunc_normal_


class ESUformerGraphFuse(nn.Module):
    """UformerGraphFuse with batch_first epi Transformer (project E-S pretrain)."""

    def __init__(
        self,
        num_heads: int = 4,
        patch_size: int = 2,
        embed_dim: int = 256,
        in_dim: int = 2,
        dropout: float = 0.0,
        depths: int = 2,
        token_mlp: str = "leff",
        mlp_ratio: int = 2,
        mode: str = "pretrain",
        loss_mode: str = "translation",
    ):
        super().__init__()
        ImageToPatches, Downsampling2DTransformer, trunc_normal_ = _import_map_components()

        self.mode = mode
        self.loss_mode = loss_mode
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.seq_input_projection = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.seq_downsampleTrans = Downsampling1DTransformer(
            embed_dim=embed_dim, dropout=dropout, num_heads=num_heads, depth=depths
        )

        self.to_patches = ImageToPatches(patch_size)
        self.patch_embedding = nn.Linear(patch_size * patch_size * 1, embed_dim)
        self.map_downsampleTrans = Downsampling2DTransformer(
            num_heads=num_heads,
            patch_size=patch_size,
            embed_dim=embed_dim,
            in_dim=in_dim,
            dropout=dropout,
            depths=depths,
            token_mlp=token_mlp,
            mlp_ratio=mlp_ratio,
        )

        self.apply(lambda m: self._init_weights(m, trunc_normal_))

        self.temp = nn.Parameter(0.07 * torch.ones([]))
        self.epi_share_proj = nn.Linear(embed_dim * 8, embed_dim * 4)
        self.map_share_proj = nn.Linear(embed_dim * 8, embed_dim * 4)
        self.epi_independent_proj = nn.Linear(embed_dim * 8, embed_dim * 4)
        self.map_independent_proj = nn.Linear(embed_dim * 8, embed_dim * 4)
        self.mlp_e2m = nn.Linear(embed_dim * 8, embed_dim * 8)
        self.mlp_m2e = nn.Linear(embed_dim * 8, embed_dim * 8)
        self.adaptive_pool_epi = nn.AdaptiveAvgPool1d(9)
        self.adaptive_pool_map = nn.AdaptiveAvgPool1d(12)
        self.margin_loss = nn.MarginRankingLoss(margin=0.5)

    @staticmethod
    def _init_weights(m: nn.Module, trunc_normal_) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def contrastive_loss(self, epi: torch.Tensor, map_: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.temp.clamp_(0.001, 0.5)
        sim_o2r = torch.matmul(epi, map_.permute(1, 0)) / self.temp
        sim_r2d = torch.matmul(map_, epi.permute(1, 0)) / self.temp
        with torch.no_grad():
            sim_targets = torch.zeros(sim_o2r.size(), device=epi.device)
            sim_targets.fill_diagonal_(1)
        loss_o2r = -torch.sum(F.log_softmax(sim_o2r, dim=1) * sim_targets, dim=1).mean()
        loss_r2o = -torch.sum(F.log_softmax(sim_r2d, dim=1) * sim_targets, dim=1).mean()
        return (loss_o2r + loss_r2o) / 2

    def orthogonal_loss(
        self,
        original_v: torch.Tensor,
        independent_v: torch.Tensor,
        original_t: torch.Tensor,
        independent_t: torch.Tensor,
    ) -> torch.Tensor:
        original_v = original_v.unsqueeze(1)
        independent_v = independent_v.unsqueeze(2)
        original_t = original_t.unsqueeze(1)
        independent_t = independent_t.unsqueeze(2)
        dot_product_v = torch.bmm(original_v, independent_v).squeeze() ** 2
        dot_product_t = torch.bmm(original_t, independent_t).squeeze() ** 2
        return (dot_product_v + dot_product_t).mean()

    def translation_loss_seq(self, epi_concat: torch.Tensor, map_concat: torch.Tensor) -> torch.Tensor:
        epi_tmp = self.adaptive_pool_epi(epi_concat.permute(0, 2, 1)).permute(0, 2, 1)
        map_tmp = self.adaptive_pool_map(map_concat.permute(0, 2, 1)).permute(0, 2, 1)
        epi_emd_map = self.mlp_e2m(epi_tmp)
        map_emd_epi = self.mlp_m2e(map_tmp)
        epi_emd_map = epi_emd_map / torch.norm(epi_emd_map, dim=2, keepdim=True)
        map_emd_epi = map_emd_epi / torch.norm(map_emd_epi, dim=2, keepdim=True)
        e2m_loss = torch.mean(
            torch.norm(epi_emd_map - map_concat / torch.norm(map_concat, dim=2, keepdim=True), dim=2)
        )
        m2e_loss = torch.mean(
            torch.norm(map_emd_epi - epi_concat / torch.norm(epi_concat, dim=2, keepdim=True), dim=2)
        )
        return (e2m_loss + m2e_loss) / 2

    def all_loss(self, epi: torch.Tensor, map_: torch.Tensor):
        epi_share_feat = F.normalize(self.epi_share_proj(epi), dim=-1)
        map_share_feat = F.normalize(self.map_share_proj(map_), dim=-1)
        epi_independent_feat = F.normalize(self.epi_independent_proj(epi), dim=-1)
        map_independent_feat = F.normalize(self.map_independent_proj(map_), dim=-1)

        epi_concat_embed = torch.cat([epi_share_feat, epi_independent_feat], dim=-1)
        map_concat_embed = torch.cat([map_share_feat, map_independent_feat], dim=-1)

        epi_share_mean = torch.mean(epi_share_feat, dim=1)
        map_share_mean = torch.mean(map_share_feat, dim=1)
        epi_independent_mean = torch.mean(epi_independent_feat, dim=1)
        map_independent_mean = torch.mean(map_independent_feat, dim=1)

        contra_loss = self.contrastive_loss(epi_share_mean, map_share_mean)
        trans_loss = self.translation_loss_seq(epi_concat_embed, map_concat_embed)
        orth_loss = self.orthogonal_loss(
            epi_share_mean, epi_independent_mean, map_share_mean, map_independent_mean
        )
        return (contra_loss, trans_loss, orth_loss), (epi_concat_embed, map_concat_embed)

    def forward(self, map_data: torch.Tensor, graph_data: torch.Tensor):
        input_ = self.seq_input_projection(graph_data)
        epi_embed, _ = self.seq_downsampleTrans(input_)

        x2 = self.to_patches(map_data)
        x2 = self.patch_embedding(x2)
        map_embed = self.map_downsampleTrans(x2)

        all_loss, _ = self.all_loss(epi_embed, map_embed)
        return all_loss

    def encode_epi(self, graph_data: torch.Tensor) -> dict[str, torch.Tensor]:
        proj = self.seq_input_projection(graph_data)
        epi_embed, _ = self.seq_downsampleTrans(proj)
        ei_tok = F.normalize(self.epi_share_proj(epi_embed), dim=-1)
        es_tok = F.normalize(self.epi_independent_proj(epi_embed), dim=-1)
        return {
            "epi_embed": epi_embed,
            "E_I": ei_tok.mean(dim=1),
            "E_S": es_tok.mean(dim=1),
            "E_IS": torch.cat([ei_tok, es_tok], dim=-1).mean(dim=1),
        }

    def architecture_audit(self) -> dict[str, Any]:
        layers = []
        for name, module in self.named_modules():
            if isinstance(module, nn.TransformerEncoderLayer):
                layers.append({"name": name, "batch_first": _layer_batch_first(module)})
        return {
            "n_transformer_encoder_layers": len(layers),
            "all_batch_first_true": all(x["batch_first"] for x in layers) if layers else False,
            "layers": layers,
            "init": "random",
            "official_mixhic_weights_compatible": False,
        }
