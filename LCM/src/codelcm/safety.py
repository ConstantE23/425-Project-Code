from __future__ import annotations

import os
import re
import sys
from enum import StrEnum


class Phase(StrEnum):
    SETUP = "setup (online)"
    PROCESSING = "processing (offline)"


def announce_phase(phase: Phase, command: str, *, quiet: bool = False) -> None:
    if not quiet:
        print(f"[PHASE: {phase.value}] command={command}", file=sys.stderr)


def enforce_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


_UNSAFE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")


def restrict_decoded_text(
    raw_text: str,
    *,
    mode: str = "recon",
    predicted: bool = False,
    restricted: bool = True,
) -> str:
    cleaned = _UNSAFE_CONTROL_RE.sub("", raw_text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not restricted:
        if predicted:
            return f"[PREDICTED] {cleaned}"
        return cleaned

    provenance = "PREDICTED" if predicted else "OBSERVED"
    if mode == "describe":
        return f"@@{provenance}::DESC@@ {cleaned}"

    tokens = cleaned.split(" ") if cleaned else []
    inert_tokens = " | ".join(f"TOK<{tok}>" for tok in tokens)
    return f"@@{provenance}::IR@@ {inert_tokens}"
