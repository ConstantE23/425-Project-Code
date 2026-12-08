from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression

from codelcm.lcm.base_lcm import BaseLCM
from codelcm.lcm.two_tower_lcm import TwoTowerLCM


@dataclass
class DetectorConfig:
    d_model: int = 384
    pooling: str = "attention"
    hidden_dim: int = 256
    dropout: float = 0.1
    loss_type: str = "focal"
    focal_gamma: float = 2.0
    det_loss_weight: float = 0.25
    aux_lcm_weight: float = 1.0
    unfreeze_top_layers: int = 1


class DetectionHead(nn.Module):
    def __init__(self, config: DetectorConfig) -> None:
        super().__init__()
        self.config = config
        if config.pooling not in ("attention", "last"):
            raise ValueError(f"Unsupported pooling={config.pooling!r}; use 'attention' or 'last'")
        if config.pooling == "attention":
            self.attn_scorer: nn.Module | None = nn.Sequential(
                nn.Linear(config.d_model, max(16, config.d_model // 4)),
                nn.Tanh(),
                nn.Linear(max(16, config.d_model // 4), 1),
            )
        else:
            self.attn_scorer = None

        self.mlp = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden.shape
        if self.attn_scorer is not None:
            scores = self.attn_scorer(hidden).squeeze(-1)
            if pad_mask is not None:
                scores = scores.masked_fill(pad_mask, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = torch.nan_to_num(weights, nan=0.0)
            pooled = torch.bmm(weights.unsqueeze(1), hidden).squeeze(1)
        else:
            weights = torch.zeros((bsz, seq_len), device=hidden.device, dtype=hidden.dtype)
            if pad_mask is not None:
                lengths = (~pad_mask).sum(dim=1).clamp(min=1) - 1
            else:
                lengths = torch.full((bsz,), seq_len - 1, device=hidden.device, dtype=torch.long)
            batch_idx = torch.arange(bsz, device=hidden.device)
            pooled = hidden[batch_idx, lengths, :]
            weights[batch_idx, lengths] = 1.0

        logits = self.mlp(pooled).squeeze(-1)
        return logits, weights


class LCMDetector(nn.Module):
    def __init__(self, lcm: BaseLCM | TwoTowerLCM, config: DetectorConfig) -> None:
        super().__init__()
        self.lcm = lcm
        self.config = config
        self.head = DetectionHead(config)
        self._apply_freezing()

    def _apply_freezing(self) -> None:
        for p in self.lcm.parameters():
            p.requires_grad = False
        n_unfreeze = self.config.unfreeze_top_layers
        if n_unfreeze > 0:
            layers = list(self.lcm.layers)
            for layer in layers[-n_unfreeze:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if isinstance(self.lcm, BaseLCM):
                for p in self.lcm.final_norm.parameters():
                    p.requires_grad = True
                for p in self.lcm.postnet.parameters():
                    p.requires_grad = True
            else:
                for p in self.lcm.ctx_norm.parameters():
                    p.requires_grad = True

    def forward(
        self,
        z_seq: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        return_attn_weights: bool = False,
    ) -> dict[str, Any]:
        hidden, lcm_attns = self.lcm.encode_context(
            z_seq, pad_mask=pad_mask, return_attn_weights=return_attn_weights
        )
        logits, pool_weights = self.head(hidden, pad_mask=pad_mask)
        return {
            "logits": logits,
            "pool_weights": pool_weights,
            "hidden": hidden,
            "lcm_attns": lcm_attns,
        }


def compute_detection_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    loss_type: str = "focal",
    pos_weight: float = 1.0,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    targets = labels.float()
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
    if loss_type == "weighted_bce":
        return bce.mean()
    if loss_type == "focal":
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        modulating = (1.0 - pt).pow(focal_gamma)
        return (modulating * bce).mean()
    raise ValueError(f"Unknown loss_type={loss_type!r}")


def choose_threshold_for_fpr(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    target_fpr: float,
) -> float:
    benign_scores = val_scores[val_labels == 0]
    if benign_scores.size == 0:
        return 0.5
    quantile = max(0.0, min(1.0, 1.0 - target_fpr))
    return float(np.quantile(benign_scores, quantile))


class ScoreCalibrator:
    def __init__(self, method: str = "temperature") -> None:
        if method not in ("temperature", "isotonic"):
            raise ValueError(f"Unsupported calibration method={method!r}")
        self.method = method
        self.temperature: float = 1.0
        self._iso: IsotonicRegression | None = None

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> ScoreCalibrator:
        if self.method == "temperature":
            logits_t = torch.tensor(val_logits, dtype=torch.float32)
            labels_t = torch.tensor(val_labels, dtype=torch.float32)
            log_temp = nn.Parameter(torch.zeros(1))
            opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

            def _closure() -> torch.Tensor:
                opt.zero_grad()
                temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
                loss = F.binary_cross_entropy_with_logits(logits_t / temp, labels_t)
                loss.backward()
                return loss

            opt.step(_closure)
            self.temperature = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
        else:
            probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(probs, val_labels.astype(np.float64))
            self._iso = iso
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        if self.method == "temperature":
            scaled = np.clip(logits / self.temperature, -30.0, 30.0)
            return np.asarray(1.0 / (1.0 + np.exp(-scaled)), dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        if self._iso is None:
            return np.asarray(probs, dtype=np.float64)
        return np.asarray(self._iso.predict(probs), dtype=np.float64)

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {"method": self.method, "temperature": self.temperature}
        if self._iso is not None:
            state["iso_x"] = self._iso.X_thresholds_.tolist()
            state["iso_y"] = self._iso.y_thresholds_.tolist()
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> ScoreCalibrator:
        cal = cls(method=str(state["method"]))
        cal.temperature = float(state.get("temperature", 1.0))
        if cal.method == "isotonic" and "iso_x" in state and "iso_y" in state:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(np.asarray(state["iso_x"]), np.asarray(state["iso_y"]))
            cal._iso = iso
        return cal
