# Run: python3 make_concepts.py <code_dir> <output_dir_or_file>
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

GHIDRA_MARK = re.compile(r"^// ---- (?P<name>.+?) @ (?P<addr>[0-9A-Fa-f]+) ----[ \t]*$", re.M)
TYPE_KW = re.compile(r"\b(class|struct|interface|enum|record)\s+\w")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
LINE_COMMENT = re.compile(r"^[ \t]*//.*$|(?<=\s)//[^\n\"]*$", re.M)

AUTO_NAME = re.compile(
    r"\b(?P<kind>thunk_FUN|FUN|SUB|DAT|PTR|UNK|EXT|LAB|caseD|switchD|s|u)_"
    r"(?P<rest>(?:\w*?_)?[0-9A-Fa-f]{6,})\b"
)
KIND_GROUP = {
    "thunk_FUN": "func", "FUN": "func", "SUB": "func",
    "DAT": "data", "PTR": "data", "UNK": "data", "EXT": "data",
    "LAB": "label", "caseD": "label", "switchD": "label",
    "s": "str", "u": "str",
}


class Renamer:
    def __init__(self) -> None:
        self._maps: dict[str, dict[str, str]] = {}

    def __call__(self, text: str) -> str:
        def sub(m: re.Match[str]) -> str:
            group = KIND_GROUP[m.group("kind")]
            table = self._maps.setdefault(group, {})
            key = m.group(0)
            if key not in table:
                table[key] = f"{group}_{len(table) + 1}"
            return table[key]

        return AUTO_NAME.sub(sub, text)


def _clean_lines(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    out: list[str] = []
    for ln in lines:
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip()


def normalize_c(text: str, renamer: Renamer) -> str:
    text = BLOCK_COMMENT.sub("", text)
    text = LINE_COMMENT.sub("", text)
    return _clean_lines(renamer(text))


def normalize_cs(text: str) -> str:
    text = BLOCK_COMMENT.sub("", text)
    text = LINE_COMMENT.sub("", text)
    return _clean_lines(text)


def split_ghidra(text: str) -> list[tuple[str, str]]:
    marks = list(GHIDRA_MARK.finditer(text))
    out: list[tuple[str, str]] = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.group("name"), text[m.end():end].strip()))
    return out


def _member_name(header: str) -> str:
    header = re.sub(r"\[[^\]]*\]", " ", header)
    calls = re.findall(r"([~\w]+)\s*(?:<[^>()]*>)?\s*\(", header)
    if calls:
        return calls[-1]
    words = re.findall(r"[~\w]+", header)
    return words[-1] if words else "member"


def split_csharp(text: str) -> list[tuple[str, str]]:
    n = len(text)
    i = 0
    stmt_start = 0
    stack: list[dict[str, Any]] = []
    members: list[tuple[str, str]] = []
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "/" and nxt == "*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == "@" and nxt == '"':
            i += 2
            while i < n:
                if text[i] == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        i += 2
                        continue
                    break
                i += 1
            i += 1
            continue
        if c in "\"'":
            quote = c
            i += 1
            while i < n and text[i] != quote:
                i += 2 if text[i] == "\\" else 1
            i += 1
            continue
        if c == "{":
            header = text[stmt_start:i].strip()
            parent = stack[-1]["kind"] if stack else None
            if header.startswith("namespace"):
                kind = "ns"
            elif TYPE_KW.search(header) and "=" not in header:
                kind = "type"
            else:
                kind = "other"
            is_member = kind == "other" and parent == "type"
            stack.append({"kind": kind, "member": is_member, "start": stmt_start, "header": header})
            stmt_start = i + 1
        elif c == "}":
            if not stack:
                return []
            top = stack.pop()
            if top["member"]:
                members.append((_member_name(top["header"]), text[top["start"]:i + 1].strip()))
            stmt_start = i + 1
        elif c == ";":
            stmt_start = i + 1
        i += 1
    return [] if stack else members


def chunk_text(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for line in text.split("\n"):
        while len(line) > max_chars:
            if cur:
                chunks.append("\n".join(cur))
                cur, size = [], 0
            chunks.append(line[:max_chars])
            line = line[max_chars:]
        if size + len(line) + 1 > max_chars and cur:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def find_result_file(folder: Path) -> tuple[Path, str] | None:
    for ext, fmt in ((".c", "ghidra_c"), (".cs", "ilspy_cs")):
        f = folder / f"{folder.name}{ext}"
        if f.is_file() and f.stat().st_size > 0:
            return f, fmt
    return None


def document_concepts(
    path: Path, fmt: str, min_chars: int, max_chars: int, stats: dict[str, int]
) -> list[tuple[str, dict[str, Any]]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    renamer = Renamer()
    if fmt == "ghidra_c":
        pieces = [(name, normalize_c(body, renamer)) for name, body in split_ghidra(raw)]
        modality = "ghidra_c"
    else:
        pieces = [(name, normalize_cs(body)) for name, body in split_csharp(raw)]
        if not pieces:
            pieces = [("file", normalize_cs(raw))]
            stats["fallback_whole_file"] += 1
        modality = "ilspy_cs"
    out: list[tuple[str, dict[str, Any]]] = []
    for _name, body in pieces:
        if len(body) < min_chars:
            stats["dropped_short"] += 1
            continue
        parts = chunk_text(body, max_chars)
        if len(parts) > 1:
            stats["rechunked"] += 1
        for k, part in enumerate(parts):
            meta: dict[str, Any] = {"source_format": fmt, "chars": len(part)}
            if len(parts) > 1:
                meta["part"] = [k + 1, len(parts)]
            out.append((part, {"modality": modality, "meta": meta}))
    return out


def percentile(sorted_vals: list[int], p: float) -> int:
    if not sorted_vals:
        return 0
    return sorted_vals[min(len(sorted_vals) - 1, int(p * len(sorted_vals)))]


def build(args: argparse.Namespace) -> int:
    min_chars = 40
    max_chars = 6000
    results = args.results_dir.resolve()
    if not results.is_dir():
        print(f"not a directory: {results}", file=sys.stderr)
        return 2
    out = args.out.resolve()
    if out.is_dir() or out.suffix != ".jsonl":
        out = out / "concepts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    stats = {"dropped_short": 0, "rechunked": 0, "fallback_whole_file": 0}
    skipped: dict[str, list[str]] = {"no_output": [], "no_concepts": []}
    lengths: list[int] = []
    n_docs = n_concepts = 0
    by_format: dict[str, int] = {}

    lines: list[str] = []
    for folder in sorted(p for p in results.iterdir() if p.is_dir()):
        found = find_result_file(folder)
        if found is None:
            skipped["no_output"].append(folder.name)
            continue
        path, fmt = found
        concepts = document_concepts(path, fmt, min_chars, max_chars, stats)
        if not concepts:
            skipped["no_concepts"].append(folder.name)
            continue
        for pos, (text, extra) in enumerate(concepts):
            rec: dict[str, Any] = {
                "doc_id": folder.name,
                "position": pos,
                "concept_id": f"{folder.name}:{pos:05d}",
                "text": text,
                "modality": extra["modality"],
                "meta": extra["meta"],
            }
            lines.append(json.dumps(rec, ensure_ascii=False))
            lengths.append(len(text))
        n_docs += 1
        n_concepts += len(concepts)
        by_format[fmt] = by_format.get(fmt, 0) + 1

    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8", newline="\n")
    os.replace(tmp, out)

    lengths.sort()
    print(f"wrote {n_concepts} concepts from {n_docs} documents -> {out}")
    print(f"  formats: {by_format}")
    print(f"  concept chars: p50={percentile(lengths, .5)} p95={percentile(lengths, .95)} "
          f"p99={percentile(lengths, .99)} max={lengths[-1] if lengths else 0}")
    print(f"  dropped (< {min_chars} chars): {stats['dropped_short']}   "
          f"re-chunked (> {max_chars} chars): {stats['rechunked']}   "
          f"C# whole-file fallbacks: {stats['fallback_whole_file']}")
    for why, names in skipped.items():
        if names:
            shown = ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
            print(f"  skipped {len(names)} ({why}): {shown}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", type=Path, help="results folder written by decompile.py")
    ap.add_argument("out", type=Path, help="output folder or concepts.jsonl file")
    return build(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
