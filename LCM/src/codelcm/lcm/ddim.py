from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _logit(x: float) -> float:
    return math.log(x / (1.0 - x))


def betas_for_alpha_bar(
    num_diffusion_timesteps: int,
    max_beta: float = 0.999,
    alpha_transform_type: Literal["cosine", "exp", "sigmoid"] = "cosine",
    sigmoid_alpha: float = 1.5,
    sigmoid_beta: float = 0.0,
) -> Tensor:
    if alpha_transform_type == "cosine":
        def alpha_bar_fn(t: float) -> float:
            return math.cos((t + 0.008) / 1.008 * math.pi / 2.0) ** 2

    elif alpha_transform_type == "sigmoid":
        def alpha_bar_fn(t: float) -> float:
            eps = 1e-12
            clamped = max(eps, min(1.0 - eps, t))
            return _sigmoid(sigmoid_beta - sigmoid_alpha * _logit(clamped))

    elif alpha_transform_type == "exp":
        def alpha_bar_fn(t: float) -> float:
            return math.exp(t * -12.0)

    else:
        raise ValueError(f"Unsupported alpha_transform_type: {alpha_transform_type!r}")

    betas: list[float] = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1.0 - alpha_bar_fn(t2) / alpha_bar_fn(t1), max_beta))
    return torch.tensor(betas, dtype=torch.float32)


def rescale_zero_terminal_snr(betas: Tensor) -> Tensor:
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = alphas_cumprod.sqrt()

    alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
    alphas_bar_sqrt_t = alphas_bar_sqrt[-1].clone()

    alphas_bar_sqrt = alphas_bar_sqrt - alphas_bar_sqrt_t
    alphas_bar_sqrt = alphas_bar_sqrt * (
        alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_t).clamp(min=1e-8)
    )

    alphas_bar = alphas_bar_sqrt**2
    alphas_new = alphas_bar[1:] / alphas_bar[:-1].clamp(min=1e-12)
    alphas_new = torch.cat([alphas_bar[0:1], alphas_new])
    return (1.0 - alphas_new).clamp(min=0.0, max=1.0)


@dataclass
class DDIMSchedulerOutput:
    prev_sample: Tensor
    pred_original_sample: Tensor


@dataclass
class DDIMSchedulerConfig:
    num_diffusion_train_steps: int = 100
    beta_start: float = 0.0001
    beta_end: float = 0.02
    beta_schedule: Literal["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"] = (
        "squaredcos_cap_v2"
    )
    scaled_linear_exponent: float = 2.0
    sigmoid_schedule_alpha: float = 1.5
    sigmoid_schedule_beta: float = 0.0
    clip_sample: bool = False
    clip_sample_range: float = 1.0
    set_alpha_to_one: bool = True
    prediction_type: Literal["sample", "epsilon", "v_prediction"] = "sample"
    rescale_betas_zero_snr: bool = True
    timestep_spacing: Literal["linspace", "leading", "trailing"] = "trailing"


class DDIMScheduler:
    def __init__(self, config: DDIMSchedulerConfig) -> None:
        self.config = config
        self.num_diffusion_train_steps = config.num_diffusion_train_steps
        self.prediction_type = config.prediction_type

        if config.beta_schedule == "linear":
            self.betas = torch.linspace(
                config.beta_start,
                config.beta_end,
                self.num_diffusion_train_steps,
                dtype=torch.float32,
            )
        elif config.beta_schedule == "scaled_linear":
            exp = config.scaled_linear_exponent
            self.betas = (
                torch.linspace(
                    config.beta_start ** (1.0 / exp),
                    config.beta_end ** (1.0 / exp),
                    self.num_diffusion_train_steps,
                    dtype=torch.float32,
                )
                ** exp
            )
        elif config.beta_schedule == "squaredcos_cap_v2":
            self.betas = betas_for_alpha_bar(
                self.num_diffusion_train_steps, alpha_transform_type="cosine"
            )
        elif config.beta_schedule == "sigmoid":
            self.betas = betas_for_alpha_bar(
                self.num_diffusion_train_steps,
                alpha_transform_type="sigmoid",
                sigmoid_alpha=config.sigmoid_schedule_alpha,
                sigmoid_beta=config.sigmoid_schedule_beta,
            )
        else:
            raise ValueError(f"Unsupported beta_schedule={config.beta_schedule!r}")

        if config.rescale_betas_zero_snr:
            self.betas = rescale_zero_terminal_snr(self.betas)

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.final_alpha_cumprod = (
            torch.tensor(1.0, dtype=torch.float32)
            if config.set_alpha_to_one
            else self.alphas_cumprod[0].clone()
        )
        self.init_noise_sigma: float = 1.0
        self.num_inference_steps: int | None = None
        self.timesteps: Tensor = torch.empty(0, dtype=torch.long)

    def set_timesteps(
        self, num_inference_steps: int, device: torch.device | str | None = None
    ) -> None:
        if num_inference_steps > self.num_diffusion_train_steps:
            raise ValueError(
                f"num_inference_steps ({num_inference_steps}) > "
                f"num_diffusion_train_steps ({self.num_diffusion_train_steps})"
            )
        self.num_inference_steps = num_inference_steps

        if self.config.timestep_spacing == "linspace":
            ts = torch.linspace(
                0,
                self.num_diffusion_train_steps - 1,
                num_inference_steps,
                device=device,
                dtype=torch.float32,
            )
            self.timesteps = torch.flip(ts, dims=(0,)).round().long()
        elif self.config.timestep_spacing == "leading":
            ratio = max(1, self.num_diffusion_train_steps // num_inference_steps)
            ts = torch.arange(
                0, self.num_diffusion_train_steps, ratio, device=device, dtype=torch.long
            )
            self.timesteps = torch.flip(ts, dims=(0,))
        elif self.config.timestep_spacing == "trailing":
            ratio_f = self.num_diffusion_train_steps / float(num_inference_steps)
            ts = (
                torch.arange(
                    float(self.num_diffusion_train_steps),
                    0.0,
                    -ratio_f,
                    device=device,
                    dtype=torch.float32,
                )
                .round()
                .long()
                - 1
            )
            self.timesteps = ts.clamp(min=0, max=self.num_diffusion_train_steps - 1)
        else:
            raise ValueError(f"Unsupported timestep_spacing={self.config.timestep_spacing!r}")

    def add_noise(self, original_samples: Tensor, noise: Tensor, timesteps: Tensor) -> Tensor:
        self.alphas_cumprod = self.alphas_cumprod.to(device=original_samples.device)
        ac = self.alphas_cumprod.to(dtype=original_samples.dtype)
        ts = timesteps.to(device=original_samples.device, dtype=torch.long)

        sqrt_alpha = ac[ts].sqrt()
        sqrt_one_minus = (1.0 - ac[ts]).clamp(min=0.0).sqrt()
        while sqrt_alpha.ndim < original_samples.ndim:
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)

        return sqrt_alpha * original_samples + sqrt_one_minus * noise

    def get_epsilon(self, model_output: Tensor, sample: Tensor, timestep: int) -> Tensor:
        self.alphas_cumprod = self.alphas_cumprod.to(device=sample.device)
        alpha_prod_t = self.alphas_cumprod[timestep].to(dtype=sample.dtype)
        beta_prod_t = (1.0 - alpha_prod_t).clamp(min=1e-8)

        if self.prediction_type == "epsilon":
            return model_output
        if self.prediction_type == "sample":
            return (sample - alpha_prod_t.sqrt() * model_output) / beta_prod_t.sqrt()
        if self.prediction_type == "v_prediction":
            return alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * sample
        raise ValueError(f"Unsupported prediction_type={self.prediction_type!r}")

    def _get_variance(self, timestep: int, prev_timestep: int, device: torch.device) -> Tensor:
        self.alphas_cumprod = self.alphas_cumprod.to(device=device)
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = (
            self.alphas_cumprod[prev_timestep]
            if prev_timestep >= 0
            else self.final_alpha_cumprod.to(device=device)
        )
        beta_prod_t = (1.0 - alpha_prod_t).clamp(min=1e-8)
        beta_prod_t_prev = (1.0 - alpha_prod_t_prev).clamp(min=0.0)
        return (beta_prod_t_prev / beta_prod_t) * (
            1.0 - alpha_prod_t / alpha_prod_t_prev.clamp(min=1e-8)
        ).clamp(min=0.0)

    def step(
        self,
        model_output: Tensor,
        timestep: int,
        sample: Tensor,
        *,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        prediction_type: str | None = None,
        epsilon_scaling: float | None = None,
    ) -> DDIMSchedulerOutput:
        if self.num_inference_steps is None:
            raise ValueError("Call set_timesteps() before step().")

        self.alphas_cumprod = self.alphas_cumprod.to(device=sample.device)
        prev_timestep = timestep - max(
            1, self.num_diffusion_train_steps // self.num_inference_steps
        )

        alpha_prod_t = self.alphas_cumprod[timestep].to(dtype=sample.dtype)
        alpha_prod_t_prev = (
            self.alphas_cumprod[prev_timestep].to(dtype=sample.dtype)
            if prev_timestep >= 0
            else self.final_alpha_cumprod.to(device=sample.device, dtype=sample.dtype)
        )
        beta_prod_t = (1.0 - alpha_prod_t).clamp(min=1e-8)

        pred_type = prediction_type or self.prediction_type
        if pred_type == "epsilon":
            pred_original_sample = (
                sample - beta_prod_t.sqrt() * model_output
            ) / alpha_prod_t.sqrt().clamp(min=1e-8)
            pred_epsilon = model_output
        elif pred_type == "sample":
            pred_original_sample = model_output
            pred_epsilon = (
                sample - alpha_prod_t.sqrt() * pred_original_sample
            ) / beta_prod_t.sqrt()
        elif pred_type == "v_prediction":
            pred_original_sample = alpha_prod_t.sqrt() * sample - beta_prod_t.sqrt() * model_output
            pred_epsilon = alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * sample
        else:
            raise ValueError(f"Unsupported prediction_type={pred_type!r}")

        if epsilon_scaling is not None:
            pred_epsilon = pred_epsilon / epsilon_scaling

        if self.config.clip_sample:
            pred_original_sample = pred_original_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        variance = self._get_variance(timestep, prev_timestep, sample.device).to(dtype=sample.dtype)
        std_dev_t = eta * variance.sqrt()
        pred_sample_direction = (1.0 - alpha_prod_t_prev - std_dev_t**2).clamp(
            min=0.0
        ).sqrt() * pred_epsilon
        prev_sample = alpha_prod_t_prev.sqrt() * pred_original_sample + pred_sample_direction

        if eta > 0.0:
            noise = torch.randn(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            prev_sample = prev_sample + std_dev_t * noise

        return DDIMSchedulerOutput(
            prev_sample=prev_sample, pred_original_sample=pred_original_sample
        )
