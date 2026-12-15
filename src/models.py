"""MIL aggregator architectures: GatedAttentionMIL and SpatialTMETransformerMIL."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttentionMIL(nn.Module):
    """Orderless Gated Attention-MIL baseline (Ilse et al., ICML 2018)."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, attn_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.attn_V = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, coords=None):
        h = self.proj(x)
        w = F.softmax(self.attn_w(self.attn_V(h) * self.attn_U(h)).squeeze(-1), dim=0)
        logit = self.head((w.unsqueeze(-1) * h).sum(dim=0)).squeeze(-1)
        return logit, w, None


class SpatialTMETransformerMIL(nn.Module):
    """2D-Positional Transformer MIL with Multi-Task Tumor & TIL Density Supervision."""

    def __init__(self, in_dim: int, d_model: int = 256, grid_size: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.row_emb = nn.Embedding(grid_size, d_model)
        self.col_emb = nn.Embedding(grid_size, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=512,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.bag_head = nn.Linear(d_model, 1)
        self.tme_head = nn.Sequential(nn.Linear(d_model, 2), nn.Sigmoid())

    def forward(self, x: torch.Tensor, coords: list[tuple[int, int]]):
        h = self.proj(x)
        r_idx = torch.tensor([c[0] for c in coords], device=x.device)
        c_idx = torch.tensor([c[1] for c in coords], device=x.device)
        h = h + self.row_emb(r_idx) + self.col_emb(c_idx)
        seq = torch.cat([self.cls_token, h.unsqueeze(0)], dim=1)
        out = self.transformer(seq).squeeze(0)
        cls_out, tile_outs = out[0], out[1:]
        logit = self.bag_head(cls_out).squeeze(-1)
        tme_pred = self.tme_head(tile_outs)
        attn_scores = F.softmax(F.cosine_similarity(cls_out.unsqueeze(0), tile_outs, dim=-1) * 5.0, dim=0)
        return logit, attn_scores, tme_pred
