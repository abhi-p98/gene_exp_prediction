"""ATAC/DNase residual AccessAdapter for frozen ChromBERT region embeddings.

Maps multi-scale assay measurements to tokens and residual-updates ChromBERT C
via cross-attention. Output remains 768-d.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AccessCore(nn.Module):
    """Cross-attend access tokens into a residual update of the global region embedding.

    Inputs:
      - global_emb: [B, 768] ChromBERT region embedding
      - access_tokens: [B, K, 768] ATAC and/or DNase tokens
    Output:
      - C: [B, 768]
    """

    def __init__(self, dim: int = 768, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.access_norm = nn.LayerNorm(dim)
        self.global_norm = nn.LayerNorm(dim)
        self.mha = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        # Gate starts at 0 → C == global_emb at init.
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.delta_norm = nn.LayerNorm(dim)
        self.head_atac = nn.Linear(dim, 5)
        self.head_dnase = nn.Linear(dim, 5)
        self.head_atac_cont = nn.Linear(dim, 1)
        self.head_dnase_cont = nn.Linear(dim, 1)

    def forward(self, global_emb: torch.Tensor, access_tokens: torch.Tensor) -> torch.Tensor:
        g_n = self.global_norm(global_emb)
        a = self.access_norm(access_tokens)
        kv = torch.cat([g_n.unsqueeze(1), a], dim=1)
        attn_out, _ = self.mha(a, kv, kv, need_weights=False)
        pooled = attn_out.mean(dim=1)
        delta = self.delta_norm(self.ff(pooled))
        return global_emb + torch.tanh(self.gate) * delta

    def predict_levels(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head_atac(c), self.head_dnase(c)

    def predict_continuous(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head_atac_cont(c).squeeze(-1), self.head_dnase_cont(c).squeeze(-1)


class AssayInputEncoder(nn.Module):
    """Map standardized multi-scale ATAC / DNase measurements to 768-d tokens."""

    def __init__(self, in_dim: int = 8, dim: int = 768, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.dim = int(dim)
        self.atac_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.dnase_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        self.assay_type_emb = nn.Embedding(2, dim)

    def encode_atac(self, x_atac: torch.Tensor) -> torch.Tensor:
        idx = torch.zeros(x_atac.shape[0], dtype=torch.long, device=x_atac.device)
        return self.atac_net(x_atac) + self.assay_type_emb(idx)

    def encode_dnase(self, x_dnase: torch.Tensor) -> torch.Tensor:
        idx = torch.ones(x_dnase.shape[0], dtype=torch.long, device=x_dnase.device)
        return self.dnase_net(x_dnase) + self.assay_type_emb(idx)


class AccessAdapter(nn.Module):
    """Residual cross-attention ChromBERT adapter driven by measured ATAC/DNase."""

    def __init__(self, in_dim: int = 8, dim: int = 768, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.dim = int(dim)
        self.assay_encoder = AssayInputEncoder(in_dim=in_dim, dim=dim, dropout=dropout)
        self.core = AccessCore(dim=dim, n_heads=n_heads, dropout=dropout)

    def forward(
        self,
        global_emb: torch.Tensor,
        x_atac: torch.Tensor | None = None,
        x_dnase: torch.Tensor | None = None,
    ) -> torch.Tensor:
        toks = []
        if x_atac is not None:
            toks.append(self.assay_encoder.encode_atac(x_atac))
        if x_dnase is not None:
            toks.append(self.assay_encoder.encode_dnase(x_dnase))
        if not toks:
            raise ValueError("At least one of x_atac or x_dnase must be provided")
        access_tokens = torch.stack(toks, dim=1)
        return self.core(global_emb, access_tokens)

    def predict_levels(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.core.predict_levels(c)

    def predict_continuous(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.core.predict_continuous(c)


def compute_losses(
    model: AccessAdapter,
    global_emb: torch.Tensor,
    x_atac: torch.Tensor | None,
    x_dnase: torch.Tensor | None,
    y_atac: torch.Tensor,
    y_dnase: torch.Tensor,
    c_atac: torch.Tensor,
    c_dnase: torch.Tensor,
    *,
    mode: str,
    cont_weight: float = 0.1,
    geom_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    if mode == "both":
        c = model(global_emb, x_atac=x_atac, x_dnase=x_dnase)
        la, ld = model.predict_levels(c)
        pa, pd = model.predict_continuous(c)
        loss_a = F.cross_entropy(la, y_atac)
        loss_d = F.cross_entropy(ld, y_dnase)
        loss_c = F.mse_loss(pa, c_atac) + F.mse_loss(pd, c_dnase)
        loss = loss_a + loss_d + cont_weight * loss_c
        logs = {
            "ce_atac": float(loss_a.detach()),
            "ce_dnase": float(loss_d.detach()),
            "acc_atac": float((la.argmax(-1) == y_atac).float().mean().detach()),
            "acc_dnase": float((ld.argmax(-1) == y_dnase).float().mean().detach()),
            "mse_cont": float(loss_c.detach()),
        }
    elif mode == "cross_atac":
        c = model(global_emb, x_atac=None, x_dnase=x_dnase)
        la, _ = model.predict_levels(c)
        pa, _ = model.predict_continuous(c)
        loss_a = F.cross_entropy(la, y_atac)
        loss_c = F.mse_loss(pa, c_atac)
        loss = loss_a + cont_weight * loss_c
        logs = {
            "ce_atac": float(loss_a.detach()),
            "acc_atac": float((la.argmax(-1) == y_atac).float().mean().detach()),
            "mse_cont": float(loss_c.detach()),
        }
    elif mode == "cross_dnase":
        c = model(global_emb, x_atac=x_atac, x_dnase=None)
        _, ld = model.predict_levels(c)
        _, pd_out = model.predict_continuous(c)
        loss_d = F.cross_entropy(ld, y_dnase)
        loss_c = F.mse_loss(pd_out, c_dnase)
        loss = loss_d + cont_weight * loss_c
        logs = {
            "ce_dnase": float(loss_d.detach()),
            "acc_dnase": float((ld.argmax(-1) == y_dnase).float().mean().detach()),
            "mse_cont": float(loss_c.detach()),
        }
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if geom_weight > 0:
        loss = loss + geom_weight * F.mse_loss(c, global_emb)
    logs["loss"] = float(loss.detach())
    return loss, logs
