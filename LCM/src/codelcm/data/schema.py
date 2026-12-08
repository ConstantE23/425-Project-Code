from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class MissingDataError(FileNotFoundError):
    pass


@dataclass
class ConceptRecord:
    doc_id: str
    position: int
    concept_id: str
    text: str
    modality: str | None = None
    description: str | None = None
    label: int | None = None
    timestamp: Any = None
    meta: dict[str, Any] = field(default_factory=dict)


def load_concepts_jsonl(path: Path) -> list[ConceptRecord]:
    path = Path(path)
    if not path.is_file():
        raise MissingDataError(f"No concepts file at {path}. Do not fabricate real data.")
    out: list[ConceptRecord] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        for key in ("doc_id", "position", "concept_id", "text"):
            if key not in r:
                raise ValueError(f"line {n}: missing {key}")
        if r.get("label") not in (None, 0, 1):
            raise ValueError(f"line {n}: label must be 0 or 1")
        if r["concept_id"] in seen:
            raise ValueError(f"line {n}: duplicate concept_id")
        seen.add(r["concept_id"])
        out.append(ConceptRecord(**{k: r[k] for k in ConceptRecord.__dataclass_fields__ if k in r}))
    if not out:
        raise MissingDataError(f"{path} is empty. Do not fabricate real data.")
    return out
