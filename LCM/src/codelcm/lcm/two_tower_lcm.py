from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from codelcm.lcm.base_lcm import (
    LCMConfig,
    LCMFrontend,
    LCMProjection,
    build_causal_layers,
    build_dropout,
)
from codelcm.lcm.ddim import DDIMScheduler, DDIMSchedulerConfig
from codelcm.lcm.layers import build_norm
from codelcm.lcm.sequence import RobustConceptScaler
from codelcm.models.rope import FeedForward


@dataclass
class DiffusionConfig:
    num_train_steps: int = 100
    num_sample_steps: int = 40
    cfg_scale: float = 3.0
    guidance_rescale: float = 0.7
    initial_noise_scale: float = 0.6
    epsilon_scaling: float = 1.00045
    cond_drop_prob: float = 0.15
    clip_noise: float = 10.0
    ddim_eta: float = 0.0
    beta_schedule: Literal["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"] = (
        "squaredcos_cap_v2"
    )
    rescale_betas_zero_snr: bool = True
    timestep_spacing: Literal["linspace", "leading", "trailing"] = "trailing"
    prediction_type: Literal["sample", "epsilon", "v_prediction"] = "sample"
    max_concepts: int = 128


@dataclass
class TwoTowerLCMConfig:
    lcm: LCMConfig = field(default_factory=LCMConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    denoiser_layers: int = 4


class DiTTimestepEncoder(nn.Module):
    def __init__(self, embedding_dim: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.frequency_embedding_size = frequency_embedding_size
        self.fc1 = nn.Linear(frequency_embedding_size, embedding_dim, bias=True)
        self.nonlin = nn.SiLU()
        self.fc2 = nn.Linear(embedding_dim, embedding_dim, bias=True)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    @staticmethod
    def sinusoidal_timestep_embedding(
        timesteps: torch.Tensor, frequency_embedding_size: int, max_period: float = 10000.0
    ) -> torch.Tensor:
        half = frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(0, half, dtype=torch.float32, device=timesteps.device)
            / max(1, half)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if frequency_embedding_size % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        orig_shape = timesteps.shape
        flat = timesteps.reshape(-1)
        t_freq = self.sinusoidal_timestep_embedding(flat, self.frequency_embedding_size)
        t_freq = t_freq.to(dtype=self.fc1.weight.dtype)
        out = self.fc2(self.nonlin(self.fc1(t_freq)))
        return cast(torch.Tensor, out.view(*orig_shape, self.embedding_dim))


class AdaLNModulator(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.activate = nn.SiLU()
        self.fc = nn.Linear(input_dim, 9 * output_dim, bias=True)
        nn.init.constant_(self.fc.weight, 0.0)
        nn.init.constant_(self.fc.bias, 0.0)

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mod_san, mod_ca, mod_ffn = self.fc(self.activate(context)).chunk(3, dim=-1)
        return mod_san, mod_ca, mod_ffn


class LCMDenoiserLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attention_layer_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.ffn_layer_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = FeedForward(d_model=d_model, dropout=dropout)
        self.modulator = AdaLNModulator(d_model, d_model)

    def forward(
        self,
        seqs: torch.Tensor,
        emb_timesteps: torch.Tensor,
        conditioning_variables: torch.Tensor,
        *,
        self_attn_mask: torch.Tensor | None = None,
        cross_attention_mask: torch.Tensor | None = None,
        conditioning_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod_san, mod_ca, mod_ffn = self.modulator(emb_timesteps)

        shift, scale, gate = mod_san.chunk(3, dim=-1)
        h = self.self_attn_layer_norm(seqs) * (1.0 + scale) + shift
        sa_out, _ = self.self_attn(
            query=h, key=h, value=h, attn_mask=self_attn_mask, need_weights=False
        )
        seqs = seqs + gate * torch.nan_to_num(sa_out, nan=0.0)

        shift, scale, gate = mod_ca.chunk(3, dim=-1)
        h = self.cross_attention_layer_norm(seqs) * (1.0 + scale) + shift
        ca_out, _ = self.cross_attention(
            query=h,
            key=conditioning_variables,
            value=conditioning_variables,
            attn_mask=cross_attention_mask,
            key_padding_mask=conditioning_pad_mask,
            need_weights=False,
        )
        seqs = seqs + gate * torch.nan_to_num(ca_out, nan=0.0)

        shift, scale, gate = mod_ffn.chunk(3, dim=-1)
        h = self.ffn_layer_norm(seqs) * (1.0 + scale) + shift
        seqs = seqs + gate * self.ffn(h)
        return seqs


def _build_shifted_causal_mask(
    seq_len: int,
    key_len: int,
    *,
    cf_guidance_prob: float = 0.0,
    device: torch.device,
) -> torch.Tensor:
    allowed = torch.ones((seq_len, key_len), device=device, dtype=torch.bool).tril(diagonal=0)
    if cf_guidance_prob > 0.0 and seq_len > 1:
        num_drop = math.floor((seq_len - 1) * cf_guidance_prob)
        if num_drop > 0:
            rows = 1 + torch.randperm(seq_len - 1, device=device)[:num_drop]
            allowed[rows, 1:] = False
    return ~allowed


class LCMDenoiser(nn.Module):
    def __init__(
        self,
        concept_dim: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_time = DiTTimestepEncoder(embedding_dim=d_model)
        self.initial_proj = LCMProjection(concept_dim, d_model)
        self.layers = nn.ModuleList(
            [
                LCMDenoiserLayer(d_model=d_model, n_heads=n_heads, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.final_proj = LCMProjection(d_model, concept_dim)

    def forward(
        self,
        seqs: torch.Tensor,
        diffusion_timesteps: torch.Tensor,
        conditioning_variables: torch.Tensor,
        *,
        conditioning_pad_mask: torch.Tensor | None = None,
        cf_guidance_prob: float = 0.0,
        inference: bool = False,
    ) -> torch.Tensor:
        emb_timesteps = self.embed_time(diffusion_timesteps)

        cond = torch.cat(
            [torch.zeros_like(conditioning_variables[:, 0:1, :]), conditioning_variables], dim=1
        )
        if conditioning_pad_mask is not None:
            zero_unmasked = torch.zeros(
                (conditioning_pad_mask.shape[0], 1),
                device=conditioning_pad_mask.device,
                dtype=torch.bool,
            )
            cond_pad: torch.Tensor | None = torch.cat([zero_unmasked, conditioning_pad_mask], dim=1)
        else:
            cond_pad = None

        h = self.initial_proj(seqs)
        seq_len = h.shape[1]
        key_len = cond.shape[1]

        self_attn_mask = ~torch.eye(seq_len, device=h.device, dtype=torch.bool)

        cross_attn_mask: torch.Tensor | None
        if inference:
            cross_attn_mask = None
        else:
            cross_attn_mask = _build_shifted_causal_mask(
                seq_len=seq_len,
                key_len=key_len,
                cf_guidance_prob=cf_guidance_prob if self.training else 0.0,
                device=h.device,
            )

        for layer in self.layers:
            h = layer(
                h,
                emb_timesteps,
                cond,
                self_attn_mask=self_attn_mask,
                cross_attention_mask=cross_attn_mask,
                conditioning_pad_mask=cond_pad,
            )

        return cast(torch.Tensor, self.final_proj(self.layer_norm(h)))


class TwoTowerLCM(nn.Module):
    variant: str = "two_tower"

    def __init__(self, config: TwoTowerLCMConfig) -> None:
        super().__init__()
        self.tt_config = config
        self.config = config.lcm
        self.diff = config.diffusion
        d_model = config.lcm.d_model
        concept_dim = config.lcm.concept_dim

        self.encoder_frontend = LCMFrontend(
            concept_dim=concept_dim,
            d_model=d_model,
            dropout_p=config.lcm.frontend_dropout,
            scale_embeddings=config.lcm.scale_embeddings,
            weight_normalization=config.lcm.weight_normalization,
        )
        self.layers = build_causal_layers(config.lcm)
        self.ctx_norm = build_norm(config.lcm.norm_type, d_model)
        self.ctx_dropout = build_dropout(config.lcm.final_dropout)

        self.denoiser = LCMDenoiser(
            concept_dim=concept_dim,
            d_model=d_model,
            n_layers=config.denoiser_layers,
            n_heads=config.lcm.n_heads,
            dropout=config.lcm.dropout,
        )
        self.noise_scheduler = DDIMScheduler(
            DDIMSchedulerConfig(
                num_diffusion_train_steps=self.diff.num_train_steps,
                beta_schedule=self.diff.beta_schedule,
                rescale_betas_zero_snr=self.diff.rescale_betas_zero_snr,
                timestep_spacing=self.diff.timestep_spacing,
                prediction_type=self.diff.prediction_type,
            )
        )

    def encode_context(
        self,
        z_seq: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        return_attn_weights: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.encoder_frontend(z_seq)
        attn_weights: list[torch.Tensor] = []
        for layer in self.layers:
            x, w = layer(x, pad_mask=pad_mask, return_attn_weights=return_attn_weights)
            if w is not None:
                attn_weights.append(w)
        return self.ctx_dropout(self.ctx_norm(x)), attn_weights

    def compute_loss(
        self,
        z_seq: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = z_seq.shape
        if seq_len < 2:
            return torch.zeros((), device=z_seq.device, dtype=z_seq.dtype)

        context, _ = self.encode_context(z_seq, pad_mask=pad_mask)
        timesteps = torch.randint(
            0, self.diff.num_train_steps, (bsz, seq_len), device=z_seq.device, dtype=torch.long
        )
        noise = torch.randn_like(z_seq)
        noisy_seqs = self.noise_scheduler.add_noise(z_seq, noise, timesteps)

        pred = self.denoiser(
            seqs=noisy_seqs,
            diffusion_timesteps=timesteps,
            conditioning_variables=context,
            conditioning_pad_mask=pad_mask,
            cf_guidance_prob=self.diff.cond_drop_prob,
            inference=False,
        )

        if self.diff.prediction_type == "sample":
            target = z_seq
        elif self.diff.prediction_type == "epsilon":
            target = noise
        else:
            ac = self.noise_scheduler.alphas_cumprod.to(device=z_seq.device, dtype=z_seq.dtype)[
                timesteps
            ].unsqueeze(-1)
            target = ac.sqrt() * noise - (1.0 - ac).clamp(min=0.0).sqrt() * z_seq

        sq_err = (pred - target).pow(2).mean(dim=-1)
        if pad_mask is not None:
            valid = (~pad_mask).to(sq_err.dtype)
            return cast(torch.Tensor, (sq_err * valid).sum() / valid.sum().clamp(min=1.0))
        return cast(torch.Tensor, sq_err.mean())

    def apply_classifier_free_guidance(self, predicted_noise: torch.Tensor) -> torch.Tensor:
        cond_pred, uncond_pred = predicted_noise.chunk(2, dim=0)
        guided = uncond_pred + self.diff.cfg_scale * (cond_pred - uncond_pred)
        if self.diff.guidance_rescale > 0.0:
            std_pos = cond_pred.std(dim=-1, keepdim=True).clamp(min=1e-6)
            std_cfg = guided.std(dim=-1, keepdim=True).clamp(min=1e-6)
            factor = self.diff.guidance_rescale * (std_pos / std_cfg) + (
                1.0 - self.diff.guidance_rescale
            )
            return factor * guided
        return guided

    @torch.no_grad()
    def sample_next(
        self,
        prefix_raw: torch.Tensor,
        scaler: RobustConceptScaler,
        *,
        seed: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        device = prefix_raw.device
        bsz = prefix_raw.shape[0]
        dim = prefix_raw.shape[-1]

        norm_prefix = scaler.transform_torch(prefix_raw)
        ctx_hidden, _ = self.encode_context(norm_prefix)

        self.noise_scheduler.set_timesteps(self.diff.num_sample_steps, device=device)
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)

        latents = (
            torch.randn((bsz, 1, dim), generator=gen, device=device, dtype=prefix_raw.dtype)
            * self.diff.initial_noise_scale
        ).clip(-self.diff.clip_noise, self.diff.clip_noise)

        do_cfg = self.diff.cfg_scale != 1.0
        if do_cfg:
            ctx_double = torch.cat([ctx_hidden, torch.zeros_like(ctx_hidden)], dim=0)
            cond_pad_double = torch.cat(
                [
                    torch.zeros((bsz, ctx_hidden.shape[1]), device=device, dtype=torch.bool),
                    torch.ones((bsz, ctx_hidden.shape[1]), device=device, dtype=torch.bool),
                ],
                dim=0,
            )
        else:
            ctx_double = ctx_hidden
            cond_pad_double = None

        final_x0 = latents
        for t_tensor in self.noise_scheduler.timesteps:
            t_val = int(t_tensor.item())
            is_max_step = t_val == self.diff.num_train_steps - 1

            if do_cfg:
                in_latents = torch.cat([latents, latents], dim=0)
                t_batch = torch.full((2 * bsz, 1), t_val, device=device, dtype=torch.long)
                model_pred = self.denoiser(
                    seqs=in_latents,
                    diffusion_timesteps=t_batch,
                    conditioning_variables=ctx_double,
                    conditioning_pad_mask=cond_pad_double,
                    inference=True,
                )
                if is_max_step:
                    out = self.noise_scheduler.step(
                        model_output=model_pred.chunk(2, dim=0)[0],
                        timestep=t_val,
                        sample=latents,
                        eta=self.diff.ddim_eta,
                        generator=gen,
                        epsilon_scaling=self.diff.epsilon_scaling,
                    )
                else:
                    pred_eps = self.noise_scheduler.get_epsilon(model_pred, in_latents, t_val)
                    guided_eps = self.apply_classifier_free_guidance(pred_eps)
                    out = self.noise_scheduler.step(
                        model_output=guided_eps,
                        timestep=t_val,
                        sample=latents,
                        eta=self.diff.ddim_eta,
                        generator=gen,
                        prediction_type="epsilon",
                        epsilon_scaling=self.diff.epsilon_scaling,
                    )
            else:
                t_batch = torch.full((bsz, 1), t_val, device=device, dtype=torch.long)
                model_pred = self.denoiser(
                    seqs=latents,
                    diffusion_timesteps=t_batch,
                    conditioning_variables=ctx_hidden,
                    inference=True,
                )
                out = self.noise_scheduler.step(
                    model_output=model_pred,
                    timestep=t_val,
                    sample=latents,
                    eta=self.diff.ddim_eta,
                    generator=gen,
                    epsilon_scaling=self.diff.epsilon_scaling,
                )

            latents = out.prev_sample.clip(-self.diff.clip_noise, self.diff.clip_noise)
            final_x0 = out.pred_original_sample

        return scaler.inverse_transform_torch(final_x0.squeeze(1))

    @torch.no_grad()
    def generate(
        self,
        prefix_raw: torch.Tensor,
        scaler: RobustConceptScaler,
        *,
        n_steps: int = 3,
        eot_embedding: torch.Tensor | None = None,
        stop_threshold: float = 0.9,
        seed: int = 42,
    ) -> dict[str, Any]:
        self.eval()
        cur = prefix_raw.clone()
        generated: list[torch.Tensor] = []
        stop_reason = "max_steps"

        for step in range(n_steps):
            if cur.shape[1] > self.config.max_concepts:
                cur = cur[:, -self.config.max_concepts :, :]
            next_z = self.sample_next(cur, scaler, seed=seed + step)

            if eot_embedding is not None:
                eot = eot_embedding.to(device=next_z.device, dtype=next_z.dtype).view(1, -1)
                cos_eot = float(F.cosine_similarity(next_z, eot, dim=-1).item())
                if cos_eot > stop_threshold:
                    stop_reason = f"eot_cosine>{stop_threshold} ({cos_eot:.4f})"
                    break

            if generated:
                cos_prev = float(F.cosine_similarity(next_z, generated[-1], dim=-1).item())
                if cos_prev > stop_threshold:
                    stop_reason = f"repeat_cosine>{stop_threshold} ({cos_prev:.4f})"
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
