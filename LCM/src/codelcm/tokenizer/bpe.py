from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from codelcm.data.audit import compute_length_report
from codelcm.data.schema import ConceptRecord, load_concepts_jsonl

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
MASK_TOKEN = "<mask>"
UNK_TOKEN = "<unk>"
DESC_TOKEN = "<desc>"

BASE_SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, MASK_TOKEN, UNK_TOKEN, DESC_TOKEN]


def modality_token(modality: str) -> str:
    return f"<mod:{modality}>"


class CodeTokenizer:
    def __init__(self, tokenizer: Tokenizer, modalities: list[str] | None = None) -> None:
        self._tok = tokenizer
        self.modalities = sorted(set(modalities or []))

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @property
    def pad_id(self) -> int:
        return self._require_id(PAD_TOKEN)

    @property
    def bos_id(self) -> int:
        return self._require_id(BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        return self._require_id(EOS_TOKEN)

    @property
    def mask_id(self) -> int:
        return self._require_id(MASK_TOKEN)

    @property
    def desc_id(self) -> int:
        return self._require_id(DESC_TOKEN)

    def _require_id(self, token: str) -> int:
        tid = self._tok.token_to_id(token)
        if tid is None:
            raise ValueError(f"Special token {token!r} not found in tokenizer vocabulary")
        return int(tid)

    def modality_id(self, modality: str | None) -> int | None:
        if not modality:
            return None
        tid = self._tok.token_to_id(modality_token(modality))
        return int(tid) if tid is not None else None

    def encode(
        self,
        text: str,
        *,
        modality: str | None = None,
        max_len: int | None = None,
        add_special_tokens: bool = True,
        mode: str = "recon",
    ) -> list[int]:
        ids: list[int] = [int(i) for i in self._tok.encode(text).ids]
        if add_special_tokens:
            prefix: list[int] = [self.bos_id]
            if mode == "describe":
                prefix.append(self.desc_id)
            else:
                mod_id = self.modality_id(modality)
                if mod_id is not None:
                    prefix.append(mod_id)
            if max_len is not None:
                budget = max(0, max_len - len(prefix) - 1)
                ids = ids[:budget]
            ids = prefix + ids + [self.eos_id]
        elif max_len is not None:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            special = {
                self.pad_id,
                self.bos_id,
                self.eos_id,
                self.mask_id,
                self.desc_id,
            }
            for mod in self.modalities:
                mid = self.modality_id(mod)
                if mid is not None:
                    special.add(mid)
            filtered = [i for i in ids if i not in special]
        else:
            filtered = ids
        return str(self._tok.decode(filtered, skip_special_tokens=skip_special_tokens))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))
        meta_path = path.with_suffix(".meta.json")
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump({"modalities": self.modalities, "vocab_size": self.vocab_size}, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> CodeTokenizer:
        tok = Tokenizer.from_file(str(path))
        meta_path = path.with_suffix(".meta.json")
        modalities: list[str] = []
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
                modalities = list(meta.get("modalities", []))
        return cls(tok, modalities=modalities)


def train_bpe_tokenizer(
    records: list[ConceptRecord],
    doc_splits: dict[str, str],
    *,
    vocab_size: int = 32000,
    min_frequency: int = 2,
) -> CodeTokenizer:
    train_records = [r for r in records if doc_splits.get(r.doc_id) == "train"]
    if not train_records:
        raise ValueError("Cannot train tokenizer: 0 records found in train split.")

    train_modalities = sorted({r.modality for r in train_records if r.modality})
    special_tokens = list(BASE_SPECIAL_TOKENS) + [modality_token(m) for m in train_modalities]

    tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=max(vocab_size, len(special_tokens) + 32),
        min_frequency=min_frequency,
        special_tokens=special_tokens,
    )

    corpus: list[str] = []
    for rec in train_records:
        corpus.append(rec.text)
        if rec.description:
            corpus.append(rec.description)

    tok.train_from_iterator(corpus, trainer=trainer)
    return CodeTokenizer(tok, modalities=train_modalities)


def run_tokenizer_stage(
    data_path: Path,
    manifest_path: Path,
    out_path: Path,
    *,
    vocab_size: int = 32000,
    min_frequency: int = 2,
) -> dict[str, Any]:
    records = load_concepts_jsonl(data_path)
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    doc_splits: dict[str, str] = dict(manifest["doc_splits"])

    tokenizer = train_bpe_tokenizer(
        records, doc_splits, vocab_size=vocab_size, min_frequency=min_frequency
    )

    if out_path.suffix == ".json":
        tok_file = out_path
        out_dir = out_path.parent
    else:
        out_dir = out_path
        tok_file = out_dir / "tokenizer.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(tok_file)

    concept_ids: list[str] = []
    doc_ids: list[str] = []
    positions: list[int] = []
    splits: list[str] = []
    token_id_lists: list[list[int]] = []
    token_lengths: list[int] = []

    for rec in records:
        ids = tokenizer.encode(rec.text, modality=rec.modality, max_len=None)
        concept_ids.append(rec.concept_id)
        doc_ids.append(rec.doc_id)
        positions.append(rec.position)
        splits.append(doc_splits[rec.doc_id])
        token_id_lists.append(ids)
        token_lengths.append(len(ids))

    table = pa.table(
        {
            "concept_id": concept_ids,
            "doc_id": doc_ids,
            "position": positions,
            "split": splits,
            "token_ids": token_id_lists,
            "token_len": token_lengths,
        }
    )
    parquet_path = out_dir / "tokens.parquet"
    pq.write_table(table, parquet_path)

    length_report = compute_length_report(token_lengths)
    summary: dict[str, Any] = {
        "tokenizer_path": str(tok_file),
        "tokens_parquet_path": str(parquet_path),
        "vocab_size": tokenizer.vocab_size,
        "modalities": tokenizer.modalities,
        "token_length_report": length_report,
    }
    with (out_dir / "token_length_report.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    return summary
