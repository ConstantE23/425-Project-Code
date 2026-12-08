from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from codelcm.models.rope import FeedForward, RoPEMultiheadSelfAttention


@dataclass
class EncoderConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    bottleneck_dim: int = 1024
    max_len: int = 512
    dropout: float = 0.1
    pooling: str = "attention"
    l2_normalize: bool = False
    pad_id: int = 0
    gradient_checkpointing: bool = False

    @classmethod
    def from_preset(cls, preset: str, vocab_size: int = 32000, **overrides: Any) -> EncoderConfig:
        presets: dict[str, dict[str, Any]] = {
            "tiny": {"d_model": 128, "n_layers": 2, "n_heads": 4, "bottleneck_dim": 1024},
            "small": {"d_model": 384, "n_layers": 6, "n_heads": 6, "bottleneck_dim": 1024},
            "base": {"d_model": 768, "n_layers": 12, "n_heads": 12, "bottleneck_dim": 1024},
        }
        if preset not in presets:
            raise ValueError(f"Unknown encoder preset '{preset}'. Choose from {list(presets)}")
        kwargs: dict[str, Any] = {"vocab_size": vocab_size, **presets[preset], **overrides}
        return cls(**kwargs)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, max_len: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPEMultiheadSelfAttention(
            d_model=d_model, n_heads=n_heads, dropout=dropout, max_seq_len=max_len, causal=False
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        attn_out, _ = self.attn(self.norm1(x), key_padding_mask=pad_mask)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class AttentionPooler(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model // 2 if d_model >= 4 else d_model),
            nn.Tanh(),
            nn.Linear(d_model // 2 if d_model >= 4 else d_model, 1),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        logits = self.score(x).squeeze(-1)
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask, float("-inf"))
        weights = F.softmax(logits, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


class ConceptEncoder(nn.Module):
    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    dropout=config.dropout,
                    max_len=config.max_len,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)

        if config.pooling == "attention":
            self.pooler: AttentionPooler | None = AttentionPooler(config.d_model)
        elif config.pooling == "mean":
            self.pooler = None
        else:
            raise ValueError(f"Unsupported pooling='{config.pooling}'; use 'attention' or 'mean'")

        self.bottleneck_proj = nn.Linear(config.d_model, config.bottleneck_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            pad_mask = input_ids.eq(self.config.pad_id)
        else:
            pad_mask = attention_mask.eq(0)

        x = self.emb_dropout(self.token_emb(input_ids))
        for layer in self.layers:
            if self.config.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, pad_mask, use_reentrant=False)
            else:
                x = layer(x, pad_mask)
        x = self.final_norm(x)

        if self.pooler is not None:
            pooled = self.pooler(x, pad_mask)
        else:
            valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
            denom = valid.sum(dim=1).clamp(min=1.0)
            pooled = (x * valid).sum(dim=1) / denom

        z = cast(torch.Tensor, self.bottleneck_proj(pooled))
        if self.config.l2_normalize:
            z = F.normalize(z, p=2, dim=-1)
        return z
