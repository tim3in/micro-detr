from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


class TokenMixing(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.dw = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.pw = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B,N,C
        y = x.transpose(1, 2)
        y = self.pw(self.dw(y))
        return y.transpose(1, 2)


class MixerBlock(nn.Module):
    def __init__(self, embed_dim: int, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        hid = int(embed_dim * mlp_ratio)
        self.norm1 = RMSNorm(embed_dim)
        self.token_mixer = TokenMixing(embed_dim)
        self.norm2 = RMSNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hid),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hid, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.token_mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class LinearCrossAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.eps = 1e-6

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qf = self.phi(self.q(q))
        kf = self.phi(self.k(kv))
        v = self.v(kv)

        kv_term = torch.einsum("bnd,bne->bde", kf, v)
        z_term = kf.sum(dim=1)
        num = torch.einsum("bqd,bde->bqe", qf, kv_term)
        den = torch.einsum("bqd,bd->bq", qf, z_term).unsqueeze(-1) + self.eps
        return self.out(num / den)


class StandardCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return out


class MicroDecoderLayer(nn.Module):
    def __init__(self, d_model: int, attn_type: str = "linear", mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.cross = LinearCrossAttention(d_model) if attn_type == "linear" else StandardCrossAttention(d_model)
        self.norm2 = RMSNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(d_model, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, d_model))

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        query = query + self.cross(self.norm1(query), memory)
        query = query + self.ffn(self.norm2(query))
        return query


@dataclass
class MicroDETConfig:
    num_classes: int = 20
    input_size: int = 96
    patch_size: int = 8
    embed_dim: int = 32
    num_blocks: int = 2
    mlp_ratio: float = 2.0
    num_queries: int = 10
    attn_type: str = "linear"
    dropout: float = 0.0


class MicroDET(nn.Module):
    def __init__(self, cfg: MicroDETConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = nn.Conv2d(3, cfg.embed_dim, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.blocks = nn.ModuleList([MixerBlock(cfg.embed_dim, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.num_blocks)])
        self.merge = nn.Linear(cfg.embed_dim * 2, cfg.embed_dim)
        self.query_embed = nn.Embedding(cfg.num_queries, cfg.embed_dim)
        self.decoder = MicroDecoderLayer(cfg.embed_dim, cfg.attn_type, cfg.mlp_ratio)
        self.class_head = nn.Linear(cfg.embed_dim, cfg.num_classes + 1)
        self.box_head = nn.Sequential(nn.Linear(cfg.embed_dim, cfg.embed_dim), nn.ReLU(inplace=True), nn.Linear(cfg.embed_dim, 4))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.patch_embed(x)
        b, c, h, w = feat.shape
        tok = feat.flatten(2).transpose(1, 2)
        mid = None
        for i, blk in enumerate(self.blocks):
            tok = blk(tok)
            if i == 0:
                mid = tok
        fine = tok
        if mid is None:
            mid = tok
        coarse = mid.transpose(1, 2).reshape(b, c, h, w)
        coarse = F.avg_pool2d(coarse, kernel_size=2, stride=2)
        coarse = coarse.flatten(2).transpose(1, 2)
        if coarse.shape[1] < fine.shape[1]:
            pad = fine.shape[1] - coarse.shape[1]
            coarse = F.pad(coarse, (0, 0, 0, pad))
        elif coarse.shape[1] > fine.shape[1]:
            coarse = coarse[:, : fine.shape[1]]
        mem = self.merge(torch.cat([fine, coarse], dim=-1))
        return mem

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        mem = self.encode(x)
        b = x.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).repeat(b, 1, 1)
        dec = self.decoder(queries, mem)
        logits = self.class_head(dec)
        boxes = torch.sigmoid(self.box_head(dec))
        return {"pred_logits": logits, "pred_boxes": boxes}
