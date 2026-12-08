from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from codelcm.data.schema import load_concepts_jsonl

SPLITS = ("train", "val", "test")


def _parse_timestamp(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def compute_length_report(lengths: list[int]) -> dict[str, Any]:
    a = np.asarray(lengths or [0])
    rep: dict[str, Any] = {"count": len(lengths), "min": int(a.min()), "max": int(a.max()),
                           "mean": round(float(a.mean()), 2)}
    for p in (50, 95, 99):
        rep[f"p{p}"] = float(np.percentile(a, p))
    for n in (256, 512, 1024):
        rep[f"pct_truncated_at_{n}"] = round(float((a > n).mean() * 100), 3)
    rep["recommended_max_len"] = 512 if rep["pct_truncated_at_512"] < 2 else 1024
    rep["warning"] = None
    return rep


def assert_zero_doc_overlap(doc_splits: dict[str, str]) -> None:
    groups = [{d for d, s in doc_splits.items() if s == name} for name in SPLITS]
    assert sum(map(len, groups)) == len(doc_splits)
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def run_audit(data_path: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    records = load_concepts_jsonl(data_path)
    docs: dict[str, Any] = {}
    for r in records:
        docs.setdefault(r.doc_id, r)
    timed = all(_parse_timestamp(r.timestamp) is not None for r in docs.values())

    def key(d: str) -> Any:
        if timed:
            return (_parse_timestamp(docs[d].timestamp), d)
        return hashlib.sha256(f"{seed}:{d}".encode()).hexdigest()

    groups: dict[Any, list[str]] = {}
    for d, r in docs.items():
        groups.setdefault(None if timed else r.label, []).append(d)
    splits: dict[str, str] = {}
    for ids in groups.values():
        ids.sort(key=key)
        n = len(ids)
        n_val = n_test = max(1, round(n * 0.15)) if n >= 3 else 0
        n_train = n - n_val - n_test
        for i, d in enumerate(ids):
            splits[d] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    assert_zero_doc_overlap(splits)

    labels = {s: {"0": 0, "1": 0, "unlabeled": 0} for s in SPLITS}
    for d, s in splits.items():
        labels[s]["unlabeled" if docs[d].label is None else str(docs[d].label)] += 1
    digest = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    report = {
        "dataset_sha256": digest,
        "n_documents": len(docs),
        "n_concepts": len(records),
        "n_with_description": sum(1 for r in records if r.description),
        "modalities": sorted({r.modality for r in records if r.modality}),
        "split_strategy": "timestamp" if timed else "doc_id_hash",
        "split_doc_counts": {s: sum(1 for v in splits.values() if v == s) for s in SPLITS},
        "split_concept_counts": {s: sum(1 for r in records if splits[r.doc_id] == s) for s in SPLITS},
        "label_counts": labels,
        "pretoken_length_report": compute_length_report(
            [len(re.findall(r"\w+|[^\w\s]", r.text)) for r in records]),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"data_path": str(data_path), "dataset_sha256": digest, "doc_splits": splits,
                "split_strategy": report["split_strategy"], "zero_doc_overlap_verified": True}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
