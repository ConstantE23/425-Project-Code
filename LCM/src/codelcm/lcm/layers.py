from __future__ import annotations

from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

FFNType = Literal["swiglu", "relu", "gelu"]
NormType = Literal["rms", "layer"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).type_as(x)


def build_norm(norm_type: NormType, dim: int) -> nn.Module:
    if norm_type == "rms":
        return RMSNorm(dim)
    if norm_type == "layer":
        return nn.LayerNorm(dim)
    raise ValueError(f"Unsupported norm_type '{norm_type}'; expected 'rms' or 'layer'")


def swiglu_inner_dim(
    inner_dim: int, inner_dim_scale: float = 2 / 3, inner_dim_to_multiple: int = 256
) -> int:
    dim = int(inner_dim * inner_dim_scale)
    if inner_dim_to_multiple != 1:
        dim = inner_dim_to_multiple * ((dim + inner_dim_to_multiple - 1) // inner_dim_to_multiple)
    return dim


class SwiGLUFeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        inner_dim: int,
        *,
        inner_dropout: float = 0.0,
        inner_dim_scale: float = 2 / 3,
        inner_dim_to_multiple: int = 256,
    ) -> None:
        super().__init__()
        hidden = swiglu_inner_dim(inner_dim, inner_dim_scale, inner_dim_to_multiple)
        self.gate_proj = nn.Linear(d_model, hidden, bias=True)
        self.inner_proj = nn.Linear(d_model, hidden, bias=True)
        self.inner_dropout = nn.Dropout(inner_dropout) if inner_dropout > 0.0 else nn.Identity()
        self.output_proj = nn.Linear(hidden, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gate_proj(x)) * self.inner_proj(x)
        return cast(torch.Tensor, self.output_proj(self.inner_dropout(h)))


class StandardFeedForward(nn.Module):
    def __init__(
        self,
        d_model: int,
        inner_dim: int,
        *,
        activation: Literal["relu", "gelu"] = "relu",
        inner_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        act: nn.Module = nn.ReLU() if activation == "relu" else nn.GELU()
        self.net = nn.Sequential(
            nn.Linear(d_model, inner_dim),
            act,
            nn.Dropout(inner_dropout),
            nn.Linear(inner_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(x))


def build_ffn(
    ffn_type: FFNType, d_model: int, inner_dim: int, *, inner_dropout: float = 0.0
) -> nn.Module:
    if ffn_type == "swiglu":
        return SwiGLUFeedForward(d_model, inner_dim, inner_dropout=inner_dropout)
    if ffn_type in ("relu", "gelu"):
        return StandardFeedForward(
            d_model, inner_dim, activation=ffn_type, inner_dropout=inner_dropout
        )
    raise ValueError(f"Unsupported ffn_type '{ffn_type}'; expected 'swiglu', 'relu' or 'gelu'")
