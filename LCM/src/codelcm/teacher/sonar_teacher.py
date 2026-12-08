from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

import numpy as np


def check_sonar_availability() -> dict[str, Any]:
    status: dict[str, Any] = {
        "sonar_available": False,
        "sonar_version": None,
        "fairseq2_version": None,
        "fallback_available": False,
        "fallback_package": None,
        "notes": [],
    }
    try:
        status["fairseq2_version"] = importlib.metadata.version("fairseq2")
    except importlib.metadata.PackageNotFoundError:
        status["notes"].append("fairseq2 not installed (sonar-space depends on fairseq2).")

    try:
        import sonar

        status["sonar_available"] = True
        try:
            status["sonar_version"] = importlib.metadata.version("sonar-space")
        except importlib.metadata.PackageNotFoundError:
            status["sonar_version"] = "unknown"
    except Exception as exc:
        status["notes"].append(
            f"sonar-space unavailable ({type(exc).__name__}: {exc}). "
            "On Linux x86_64 with Python 3.11-3.12, install via: pip install sonar-space. "
            "Otherwise fall back to a frozen sentence-transformers encoder."
        )

    try:
        import sentence_transformers

        status["fallback_available"] = True
        status["fallback_package"] = (
            f"sentence-transformers=={importlib.metadata.version('sentence-transformers')}"
        )
    except Exception:
        status["notes"].append(
            "Fallback sentence-transformers not installed. Install with: "
            "pip install 'codelcm[teacher]' during the online setup phase."
        )

    return status


def load_teacher_cache(
    embeddings_path: Path, index_path: Path
) -> tuple[np.ndarray, dict[str, int]]:
    arr = np.load(embeddings_path).astype(np.float32)
    with index_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    mapping: dict[str, int] = {str(k): int(v) for k, v in payload["concept_id_to_row"].items()}
    return arr, mapping
