from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from codelcm.models.rope import FeedForward, RoPEMultiheadSelfAttention


@dataclass
class DecoderConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 6
    n_heads: int = 12
    bottleneck_dim: int = 1024
    max_len: int = 512
    dropout: float = 0.1
    pad_id: int = 0
    gradient_checkpointing: bool = False

    @classmethod
    def from_preset(cls, preset: str, vocab_size: int = 32000, **overrides: Any) -> DecoderConfig:
        presets: dict[str, dict[str, Any]] = {
            "tiny": {"d_model": 128, "n_layers": 2, "n_heads": 4, "bottleneck_dim": 1024},
            "small": {"d_model": 384, "n_layers": 4, "n_heads": 6, "bottleneck_dim": 1024},
            "base": {"d_model": 768, "n_layers": 6, "n_heads": 12, "bottleneck_dim": 1024},
        }
        if preset not in presets:
            raise ValueError(f"Unknown decoder preset '{preset}'. Choose from {list(presets)}")
        kwargs: dict[str, Any] = {"vocab_size": vocab_size, **presets[preset], **overrides}
        return cls(**kwargs)


class BottleneckDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, max_len: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RoPEMultiheadSelfAttention(
            d_model=d_model, n_heads=n_heads, dropout=dropout, max_seq_len=max_len, causal=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model=d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        z_memory: torch.Tensor,
        tgt_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z_memory.ndim != 3 or z_memory.shape[1] != 1:
            raise ValueError(
                f"Decoder bottleneck invariant violated: expected z_memory of shape [B, 1, D], "
                f"got {tuple(z_memory.shape)}"
            )
        sa_out, _ = self.self_attn(self.norm1(x), key_padding_mask=tgt_pad_mask)
        x = x + sa_out

        with torch.autocast(device_type=x.device.type, enabled=False):
            ca_out, _ = self.cross_attn(
                query=self.norm2(x).float(),
                key=z_memory.float(),
                value=z_memory.float(),
                need_weights=False,
            )
        x = x + ca_out.to(x.dtype)
        x = x + self.ff(self.norm3(x))
        return x


class ConceptDecoder(nn.Module):
    MODE_TO_ID: dict[str, int] = {"recon": 0, "describe": 1}

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.mode_emb = nn.Embedding(2, config.d_model)
        self.z_proj = nn.Sequential(
            nn.Linear(config.bottleneck_dim, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.emb_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [
                BottleneckDecoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    dropout=config.dropout,
                    max_len=config.max_len,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def _project_bottleneck(self, z: torch.Tensor, mode: str) -> torch.Tensor:
        if z.ndim != 2 or z.shape[-1] != self.config.bottleneck_dim:
            raise ValueError(
                f"Expected z of shape [B, {self.config.bottleneck_dim}], got {tuple(z.shape)}"
            )
        if mode not in self.MODE_TO_ID:
            raise ValueError(f"Unknown decoder mode '{mode}'; expected 'recon' or 'describe'")
        mode_idx = torch.full(
            (z.shape[0],), self.MODE_TO_ID[mode], device=z.device, dtype=torch.long
        )
        with torch.autocast(device_type=z.device.type, enabled=False):
            mem = cast(torch.Tensor, self.z_proj(z.float()) + self.mode_emb(mode_idx).float())
        return mem.unsqueeze(1)

    def forward(
        self,
        z: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        mode: str = "recon",
    ) -> torch.Tensor:
        z_memory = self._project_bottleneck(z, mode)
        tgt_pad_mask = target_ids.eq(self.config.pad_id)
        x = self.emb_dropout(self.token_emb(target_ids))
        for layer in self.layers:
            if self.config.gradient_checkpointing and self.training:
                x = checkpoint(layer, x, z_memory, tgt_pad_mask, use_reentrant=False)
            else:
                x = layer(x, z_memory, tgt_pad_mask)
        x = self.final_norm(x)
        return cast(torch.Tensor, self.lm_head(x))

    @torch.no_grad()
    def generate(
        self,
        z: torch.Tensor,
        *,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int = 128,
        mode: str = "recon",
        desc_id: int | None = None,
        temperature: float = 0.0,
    ) -> list[list[int]]:
        self.eval()
        bsz = z.shape[0]
        device = z.device
        if mode == "describe" and desc_id is not None:
            generated = torch.tensor([[bos_id, desc_id]] * bsz, device=device, dtype=torch.long)
        else:
            generated = torch.full((bsz, 1), bos_id, device=device, dtype=torch.long)

        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        max_steps = min(max_new_tokens, self.config.max_len - generated.shape[1])

        for _ in range(max(0, max_steps)):
            logits = self.forward(z, generated, mode=mode)[:, -1, :]
            if temperature > 0.0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            next_tok = torch.where(
                finished.unsqueeze(-1),
                torch.full_like(next_tok, self.config.pad_id),
                next_tok,
            )
            generated = torch.cat([generated, next_tok], dim=1)
            finished = finished | next_tok.squeeze(-1).eq(eos_id)
            if bool(finished.all()):
                break

        results: list[list[int]] = []
        for row in generated.tolist():
            seq: list[int] = []
            for tid in row:
                if tid == eos_id:
                    break
                if tid != self.config.pad_id:
                    seq.append(int(tid))
            results.append(seq)
        return results
