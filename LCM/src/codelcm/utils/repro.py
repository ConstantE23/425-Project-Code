from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import yaml

BYTES_PER_MB: float = 1024.0 * 1024.0
BYTES_PER_GB: float = 1024.0 * 1024.0 * 1024.0


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def supports_bf16(device: torch.device) -> bool:
    if device.type == "cuda":
        return bool(torch.cuda.is_bf16_supported())
    return False


def get_autocast_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if precision == "bf16" and supports_bf16(device):
        return torch.bfloat16
    if precision == "fp16" and device.type == "cuda":
        return torch.float16
    return None


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def bytes_to_mb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / BYTES_PER_MB, 3)


def bytes_to_gb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / BYTES_PER_GB, 4)


def get_peak_memory_gb(device: torch.device) -> dict[str, float]:
    process = psutil.Process(os.getpid())
    cpu_gb = bytes_to_gb(process.memory_info().rss)
    gpu_gb = 0.0
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_gb = bytes_to_gb(torch.cuda.max_memory_allocated(device))
    return {"cpu_ram_gb": cpu_gb, "gpu_vram_gb": gpu_gb}


def count_parameters(model: torch.nn.Module) -> dict[str, int | float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = bytes_to_mb(total * 4)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "fp32_size_mb": size_mb,
        "fp32_size_gb": round(size_mb / 1024.0, 4),
    }


def load_yaml_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def write_run_artifacts(
    out_dir: Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
