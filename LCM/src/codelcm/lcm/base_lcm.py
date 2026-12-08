from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from codelcm.lcm.layers import FFNType, NormType, build_ffn, build_norm
from codelcm.lcm.sequence import RobustConceptScaler
from codelcm.models.rope import RoPEMultiheadSelfAttention


_ALIGNED_ARCH_FIELDS = ("ffn_type", "norm_type", "attention_dropout", "frontend_dropout")


@dataclass
class LCMConfig:
    concept_dim: int = 1024
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    max_concepts: int = 128
    dropout: float = 0.1

    attention_dropout: float = 0.0

    frontend_dropout: float = 0.0

    final_dropout: float = 0.0

    ffn_type: FFNType = "swiglu"
    ffn_inner_dim: int | None = None

    ffn_inner_dropout: float = 0.0
    norm_type: NormType = "rms"
    rope_theta: float = 10000.0
    mha_output_proj_bias: bool = True
    scale_embeddings: bool = False
    weight_normalization: bool = False
    gradient_checkpointing: bool = False

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> LCMConfig:
        presets: dict[str, dict[str, Any]] = {
            "tiny": {"d_model": 128, "n_layers": 2, "n_heads": 4},
            "small": {"d_model": 384, "n_layers": 6, "n_heads": 6},
            "base": {"d_model": 768, "n_layers": 12, "n_heads": 12},
        }
        if preset not in presets:
            raise ValueError(f"Unknown LCM preset '{preset}'. Choose from {list(presets)}")
        kwargs: dict[str, Any] = {**presets[preset], **overrides}
        return cls(**kwargs)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LCMConfig:
        data = dict(raw)
        if not any(k in data for k in _ALIGNED_ARCH_FIELDS):
            p = float(data.get("dropout", 0.1))
            data.update(
                ffn_type="gelu",
                norm_type="layer",
                attention_dropout=p,
                frontend_dropout=p,
                ffn_inner_dropout=p,
            )
        return cls(**data)


class LCMFrontend(nn.Module):
    def __init__(
        self,
        concept_dim: int,
        d_model: int,
        *,
        dropout_p: float = 0.0,
        scale_embeddings: bool = False,
        weight_normalization: bool = False,
    ) -> None:
        super().__init__()
        self.embed_scale: float = float(d_model**0.5) if scale_embeddings else 1.0
        lin = nn.Linear(concept_dim, d_model, bias=True)
        self.pre_linear: nn.Module = (
            nn.utils.parametrizations.weight_norm(lin) if weight_normalization else lin
        )
        self.dropout = nn.Dropout(dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward(self, seqs: torch.Tensor) -> torch.Tensor:
        out = cast(torch.Tensor, self.pre_linear(self.embed_scale * seqs))
        return cast(torch.Tensor, self.dropout(out))


class LCMProjection(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        weight_normalization: bool = False,
    ) -> None:
        super().__init__()
        lin = nn.Linear(input_dim, output_dim, bias=True)
        self.fc: nn.Module = (
            nn.utils.parametrizations.weight_norm(lin) if weight_normalization else lin
        )

    def forward(self, seqs: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.fc(seqs))


class CausalLCMBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        max_concepts: int,
        *,
        attention_dropout: float | None = None,
        attn_residual_dropout: float = 0.0,
        ffn_type: FFNType = "gelu",
        ffn_inner_dim: int | None = None,
        ffn_inner_dropout: float | None = None,
        norm_type: NormType = "layer",
        rope_theta: float = 10000.0,
        mha_output_proj_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = build_norm(norm_type, d_model)
        self.attn = RoPEMultiheadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout if attention_dropout is None else attention_dropout,
            max_seq_len=max_concepts + 4,
            causal=True,
            rope_base=rope_theta,
            out_proj_bias=mha_output_proj_bias,
        )
        self.attn_dropout = (
            nn.Dropout(attn_residual_dropout) if attn_residual_dropout > 0.0 else nn.Identity()
        )
        self.norm2 = build_norm(norm_type, d_model)
        self.ff = build_ffn(
            ffn_type,
            d_model,
            ffn_inner_dim if ffn_inner_dim is not None else 4 * d_model,
            inner_dropout=dropout if ffn_inner_dropout is None else ffn_inner_dropout,
        )
        self.ff_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        return_attn_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        sa_out, attn_w = self.attn(
            self.norm1(x), key_padding_mask=pad_mask, return_attn_weights=return_attn_weights
        )
        x = x + self.attn_dropout(sa_out)
        x = x + self.ff_dropout(self.ff(self.norm2(x)))
        return x, attn_w


def build_dropout(p: float) -> nn.Module:
    return nn.Dropout(p) if p > 0.0 else nn.Identity()


def build_causal_layers(config: LCMConfig) -> nn.ModuleList:
    layers = nn.ModuleList(
        [
            CausalLCMBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                dropout=config.dropout,
                max_concepts=config.max_concepts,
                attention_dropout=config.attention_dropout,
                attn_residual_dropout=config.dropout,
                ffn_type=config.ffn_type,
                ffn_inner_dim=config.ffn_inner_dim,
                ffn_inner_dropout=config.ffn_inner_dropout,
                norm_type=config.norm_type,
                rope_theta=config.rope_theta,
                mha_output_proj_bias=config.mha_output_proj_bias,
            )
            for _ in range(config.n_layers)
        ]
    )
    for layer in layers:
        cast(CausalLCMBlock, layer).attn.reset_parameters_fairseq2()
    return layers


class BaseLCM(nn.Module):
    variant: str = "base"

    def __init__(self, config: LCMConfig) -> None:
        super().__init__()
        self.config = config
        self.frontend = LCMFrontend(
            concept_dim=config.concept_dim,
            d_model=config.d_model,
            dropout_p=config.frontend_dropout,
            scale_embeddings=config.scale_embeddings,
            weight_normalization=config.weight_normalization,
        )
        self.layers = build_causal_layers(config)
        self.final_norm = build_norm(config.norm_type, config.d_model)
        self.final_dropout = build_dropout(config.final_dropout)
        self.postnet = LCMProjection(
            input_dim=config.d_model,
            output_dim=config.concept_dim,
            weight_normalization=config.weight_normalization,
        )

    def encode_context(
        self,
        z_seq: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        return_attn_weights: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.frontend(z_seq)
        attn_weights: list[torch.Tensor] = []
        for layer in self.layers:
            if self.config.gradient_checkpointing and self.training and not return_attn_weights:
                def _run(inp: torch.Tensor, blk: nn.Module = layer) -> torch.Tensor:
                    out, _ = blk(inp, pad_mask, False)
                    return cast(torch.Tensor, out)

                x = checkpoint(_run, x, use_reentrant=False)
            else:
                x, w = layer(x, pad_mask=pad_mask, return_attn_weights=return_attn_weights)
                if w is not None:
                    attn_weights.append(w)
        x = self.final_dropout(self.final_norm(x))
        return x, attn_weights

    def forward(
        self,
        z_seq: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden, _ = self.encode_context(z_seq, pad_mask=pad_mask, return_attn_weights=False)
        return cast(torch.Tensor, self.postnet(hidden))

    def compute_loss(
        self,
        z_seq: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if z_seq.shape[1] < 2:
            return torch.zeros((), device=z_seq.device, dtype=torch.float32)
        preds = self.forward(
            z_seq[:, :-1, :], pad_mask=pad_mask[:, :-1] if pad_mask is not None else None
        )
        targets = z_seq[:, 1:, :]
        sq_err = (preds.float() - targets.float()).pow(2).sum(dim=-1)
        if pad_mask is not None:
            valid = (~pad_mask[:, 1:]).to(sq_err.dtype)
            return (sq_err * valid).sum() / valid.sum().clamp(min=1.0)
        return sq_err.mean()

    @torch.no_grad()
    def predict_next(
        self,
        prefix_raw: torch.Tensor,
        scaler: RobustConceptScaler,
        *,
        sample: bool = False,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        self.eval()
        norm_prefix = scaler.transform_torch(prefix_raw)
        pred_norm = self.forward(norm_prefix)[:, -1, :]
        if sample and temperature > 0.0:
            pred_norm = pred_norm + torch.randn_like(pred_norm) * temperature
        return scaler.inverse_transform_torch(pred_norm)

    @torch.no_grad()
    def generate(
        self,
        prefix_raw: torch.Tensor,
        scaler: RobustConceptScaler,
        *,
        n_steps: int = 3,
        eot_embedding: torch.Tensor | None = None,
        stop_threshold: float = 0.9,
        repetition_threshold: float | None = None,
    ) -> dict[str, Any]:
        self.eval()
        if prefix_raw.ndim != 3 or prefix_raw.shape[0] != 1:
            raise ValueError("generate expects prefix_raw of shape [1, L, D]")

        cur = prefix_raw.clone()
        generated: list[torch.Tensor] = []
        stop_reason = "max_steps"

        for _ in range(n_steps):
            if cur.shape[1] > self.config.max_concepts:
                cur = cur[:, -self.config.max_concepts :, :]
            next_z = self.predict_next(cur, scaler)

            if eot_embedding is not None:
                eot = eot_embedding.to(device=next_z.device, dtype=next_z.dtype).view(1, -1)
                cos_eot = float(F.cosine_similarity(next_z, eot, dim=-1).item())
                if cos_eot >= stop_threshold:
                    stop_reason = f"eot_cosine>={stop_threshold} ({cos_eot:.4f})"
                    break

            if repetition_threshold is not None and generated:
                cos_prev = float(F.cosine_similarity(next_z, generated[-1], dim=-1).item())
                if cos_prev >= repetition_threshold:
                    stop_reason = f"repeat_cosine>={repetition_threshold} ({cos_prev:.4f})"
                    break

            generated.append(next_z)
            cur = torch.cat([cur, next_z.unsqueeze(1)], dim=1)

        stacked = (
            torch.cat(generated, dim=0)
            if generated
            else torch.empty((0, prefix_raw.shape[-1]), device=prefix_raw.device)
        )
        return {
            "status": "PREDICTED",
            "embeddings": stacked,
            "n_generated": len(generated),
            "stop_reason": stop_reason,
        }
