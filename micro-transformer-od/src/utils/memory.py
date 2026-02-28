from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class MemoryReport:
    param_bytes_fp32: int
    param_bytes_int8: int
    peak_activation_bytes: int


def model_param_bytes(model: torch.nn.Module) -> tuple[int, int]:
    n = sum(p.numel() for p in model.parameters())
    return n * 4, n


def estimate_activation_peak(batch: int, tokens: int, embed_dim: int, num_queries: int) -> int:
    # rough upper bound for several live tensors in encoder+decoder
    live = (
        batch * tokens * embed_dim * 3 +
        batch * (tokens // 4) * embed_dim * 2 +
        batch * num_queries * embed_dim * 4
    )
    return live * 4


def make_memory_report(model: torch.nn.Module, batch: int, tokens: int, embed_dim: int, num_queries: int) -> MemoryReport:
    fp32, int8 = model_param_bytes(model)
    return MemoryReport(fp32, int8, estimate_activation_peak(batch, tokens, embed_dim, num_queries))
