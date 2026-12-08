from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler, StandardScaler

EOT_TEXT = "End of text."


@dataclass
class ConceptSequence:
    doc_id: str
    embeddings: np.ndarray
    concept_ids: list[str]
    positions: list[int]
    label: int | None = None
    timestamp: float | str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])


class RobustConceptScaler:
    def __init__(
        self,
        *,
        normalization_method: Literal["standard", "robust", "gaussian_robust"] = "gaussian_robust",
        quantile_min: float = 25.0,
        quantile_max: float = 75.0,
        clip_proba: float | None = None,
        with_fft: bool = False,
        eps: float = 1e-4,
    ) -> None:
        self.normalization_method = normalization_method
        self.quantile_min = quantile_min
        self.quantile_max = quantile_max
        self.clip_proba = clip_proba
        self.with_fft = with_fft
        self.eps = eps
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.clip_min: np.ndarray | None = None
        self.clip_max: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.center is not None and self.scale is not None

    @staticmethod
    def fft_transform(embeddings: torch.Tensor) -> torch.Tensor:
        dtype = embeddings.dtype
        if dtype in (torch.float16, torch.bfloat16):
            embeddings = embeddings.to(dtype=torch.float32)
        freq = torch.fft.rfft(embeddings, norm="backward")
        return torch.cat([torch.real(freq), torch.imag(freq)[..., 1:-1]], dim=-1).to(dtype)

    @staticmethod
    def fft_inverse_transform(embeddings: torch.Tensor) -> torch.Tensor:
        dtype = embeddings.dtype
        if dtype in (torch.float16, torch.bfloat16):
            embeddings = embeddings.to(dtype=torch.float32)
        half = embeddings.shape[-1] // 2
        rr, im = torch.split(embeddings, [half + 1, half - 1], dim=-1)
        im = torch.cat([torch.zeros_like(im[..., :1]), im, torch.zeros_like(im[..., :1])], dim=-1)
        out = torch.fft.irfft(rr + im * 1j)
        return cast(torch.Tensor, out.to(dtype))

    def fit(
        self,
        train_embeddings: np.ndarray,
        max_samples: int = 100000,
        seed: int = 42,
    ) -> RobustConceptScaler:
        if train_embeddings.ndim != 2 or train_embeddings.shape[0] == 0:
            raise ValueError(f"Expected 2D non-empty array, got shape {train_embeddings.shape}")
        arr = train_embeddings.astype(np.float64)
        if arr.shape[0] > max_samples:
            rng = np.random.default_rng(seed)
            idx = rng.choice(arr.shape[0], size=max_samples, replace=False)
            arr = arr[idx]

        if self.with_fft:
            arr = self.fft_transform(torch.from_numpy(arr)).numpy()

        if self.normalization_method in ("robust", "gaussian_robust"):
            scaler: Any = RobustScaler(
                unit_variance=(self.normalization_method == "gaussian_robust"),
                quantile_range=(self.quantile_min, self.quantile_max),
            )
            normed = scaler.fit_transform(arr)
            center = np.asarray(scaler.center_, dtype=np.float64)
            scale = np.maximum(np.asarray(scaler.scale_, dtype=np.float64), self.eps)
        elif self.normalization_method == "standard":
            scaler = StandardScaler()
            normed = scaler.fit_transform(arr)
            center = np.asarray(scaler.mean_, dtype=np.float64)
            scale = np.maximum(np.asarray(scaler.scale_, dtype=np.float64), self.eps)
        else:
            raise ValueError(f"Unknown normalization_method={self.normalization_method!r}")

        self.center = center.astype(np.float32)
        self.scale = scale.astype(np.float32)
        if self.clip_proba is not None:
            self.clip_min = np.quantile(normed, self.clip_proba, axis=0).astype(np.float32)
            self.clip_max = np.quantile(normed, 1.0 - self.clip_proba, axis=0).astype(np.float32)
        return self

    def transform_np(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.center is None or self.scale is None:
            raise RuntimeError("RobustConceptScaler must be fitted before calling transform.")
        arr = x
        if self.with_fft:
            arr = self.fft_transform(torch.from_numpy(arr)).numpy()
        out = np.asarray((arr - self.center) / self.scale, dtype=np.float32)
        if self.clip_min is not None and self.clip_max is not None:
            out = np.clip(out, self.clip_min, self.clip_max)
        return out

    def transform_torch(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted or self.center is None or self.scale is None:
            raise RuntimeError("RobustConceptScaler must be fitted before calling transform.")
        out = self.fft_transform(x) if self.with_fft else x
        center = torch.as_tensor(self.center, device=out.device, dtype=out.dtype)
        scale = torch.as_tensor(self.scale, device=out.device, dtype=out.dtype)
        out = (out - center) / scale
        if self.clip_min is not None and self.clip_max is not None:
            cmin = torch.as_tensor(self.clip_min, device=out.device, dtype=out.dtype)
            cmax = torch.as_tensor(self.clip_max, device=out.device, dtype=out.dtype)
            out = torch.clamp(out, min=cmin, max=cmax)
        return out

    def inverse_transform_torch(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_fitted or self.center is None or self.scale is None:
            raise RuntimeError(
                "RobustConceptScaler must be fitted before calling inverse_transform."
            )
        out = x
        if self.clip_min is not None and self.clip_max is not None:
            cmin = torch.as_tensor(self.clip_min, device=out.device, dtype=out.dtype)
            cmax = torch.as_tensor(self.clip_max, device=out.device, dtype=out.dtype)
            out = torch.clamp(out, min=cmin, max=cmax)
        center = torch.as_tensor(self.center, device=out.device, dtype=out.dtype)
        scale = torch.as_tensor(self.scale, device=out.device, dtype=out.dtype)
        out = out * scale + center
        if self.with_fft:
            out = self.fft_inverse_transform(out)
        return out

    def state_dict(self) -> dict[str, Any]:
        if not self.is_fitted or self.center is None or self.scale is None:
            raise RuntimeError("Cannot serialize unfitted RobustConceptScaler.")
        state: dict[str, Any] = {
            "normalization_method": self.normalization_method,
            "quantile_min": self.quantile_min,
            "quantile_max": self.quantile_max,
            "clip_proba": self.clip_proba,
            "with_fft": self.with_fft,
            "eps": self.eps,
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
        }
        if self.clip_min is not None and self.clip_max is not None:
            state["clip_min"] = self.clip_min.tolist()
            state["clip_max"] = self.clip_max.tolist()
        return state

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> RobustConceptScaler:
        scaler = cls(
            normalization_method=state.get("normalization_method", "gaussian_robust"),
            quantile_min=float(state.get("quantile_min", 25.0)),
            quantile_max=float(state.get("quantile_max", 75.0)),
            clip_proba=state.get("clip_proba"),
            with_fft=bool(state.get("with_fft", False)),
            eps=float(state.get("eps", 1e-4)),
        )
        center_vals = state.get("center", state.get("median"))
        scale_vals = state.get("scale", state.get("iqr"))
        scaler.center = np.asarray(center_vals, dtype=np.float32)
        scaler.scale = np.asarray(scale_vals, dtype=np.float32)
        if "clip_min" in state and "clip_max" in state:
            scaler.clip_min = np.asarray(state["clip_min"], dtype=np.float32)
            scaler.clip_max = np.asarray(state["clip_max"], dtype=np.float32)
        return scaler


SonarNormalizer = RobustConceptScaler


def load_concept_sequences(
    embed_dir: Path,
    manifest_path: Path | None = None,
) -> tuple[dict[str, list[ConceptSequence]], np.ndarray | None]:
    emb_path = embed_dir / "embeddings.npy"
    idx_path = embed_dir / "index.json"
    eot_path = embed_dir / "eot_embedding.npy"

    embeddings = np.load(emb_path).astype(np.float32)
    with idx_path.open("r", encoding="utf-8") as f:
        index_rows: list[dict[str, Any]] = json.load(f)

    doc_splits: dict[str, str] = {}
    if manifest_path is not None and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        doc_splits = {str(k): str(v) for k, v in manifest.get("doc_splits", {}).items()}

    grouped_rows: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for row_idx, meta in enumerate(index_rows):
        grouped_rows[str(meta["doc_id"])].append((row_idx, meta))

    by_split: dict[str, list[ConceptSequence]] = {"train": [], "val": [], "test": [], "all": []}
    for doc_id in sorted(grouped_rows.keys()):
        items = sorted(grouped_rows[doc_id], key=lambda pair: int(pair[1]["position"]))
        row_indices = [pair[0] for pair in items]
        first = items[0][1]
        seq = ConceptSequence(
            doc_id=doc_id,
            embeddings=embeddings[row_indices],
            concept_ids=[str(pair[1]["concept_id"]) for pair in items],
            positions=[int(pair[1]["position"]) for pair in items],
            label=int(first["label"]) if first.get("label") is not None else None,
            timestamp=first.get("timestamp"),
            meta=dict(first.get("meta", {})),
        )
        by_split["all"].append(seq)
        sp = doc_splits.get(doc_id, "train")
        if sp in by_split:
            by_split[sp].append(seq)

    eot_vec = np.load(eot_path).astype(np.float32) if eot_path.exists() else None
    return by_split, eot_vec
