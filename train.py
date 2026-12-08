# Run: python train.py <malware_code_dir> <clean_code_dir>
import argparse
import json
import re
from pathlib import Path

from codelcm.data.audit import run_audit
from codelcm.tokenizer.bpe import run_tokenizer_stage
from codelcm.training.ae_trainer import embed_corpus, train_autoencoder
from codelcm.training.lcm_trainer import train_detector, train_lcm

AUTO_NAME = re.compile(r"\b(thunk_FUN|FUN|SUB|DAT|PTR|UNK|EXT|LAB|caseD|switchD|s|u)_(?:\w*?_)?[0-9A-Fa-f]{6,}\b")
KINDS = {"thunk_FUN": "func", "FUN": "func", "SUB": "func", "LAB": "label", "caseD": "label",
         "switchD": "label", "s": "str", "u": "str"}


def clean_function(text, names):
    def rename(match):
        kind = KINDS.get(match.group(1), "data")
        table = names.setdefault(kind, {})
        return table.setdefault(match.group(0), f"{kind}_{len(table) + 1}")

    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r'^[ \t]*//.*$|(?<=\s)//[^\n"]*$', "", text, flags=re.M)
    lines = [line.strip() for line in AUTO_NAME.sub(rename, text).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def split_chunks(text, limit=6000):
    if len(text) <= limit:
        yield text
        return
    lines, size = [], 0
    for line in text.split("\n"):
        while len(line) > limit:
            if lines:
                yield "\n".join(lines)
                lines, size = [], 0
            yield line[:limit]
            line = line[limit:]
        if lines and size + len(line) + 1 > limit:
            yield "\n".join(lines)
            lines, size = [], 0
        lines.append(line)
        size += len(line) + 1
    if lines:
        yield "\n".join(lines)


def write_concepts(folders, path):
    with path.open("w", encoding="utf-8") as output:
        for folder, label in folders:
            files = sorted(p for p in Path(folder).rglob("*") if p.suffix in (".c", ".cs"))
            if not files:
                raise SystemExit(f"No .c or .cs files in {folder}")
            for file in files:
                code = file.read_text(encoding="utf-8", errors="replace")
                functions = re.split(r"^// ---- .+? @ [0-9A-Fa-f]+ ----[ \t]*$", code, flags=re.M)
                names = {}
                texts = [clean_function(f, names) for f in (functions[1:] or functions)]
                chunks = [c for t in texts if len(t) >= 40 for c in split_chunks(t)]
                doc = f"{label}_{file.stem}"
                for position, text in enumerate(chunks):
                    output.write(json.dumps({
                        "doc_id": doc,
                        "position": position,
                        "concept_id": f"{doc}:{position}",
                        "text": text,
                        "modality": "ilspy_cs" if file.suffix == ".cs" else "ghidra_c",
                        "label": label,
                    }) + "\n")


parser = argparse.ArgumentParser()
parser.add_argument("malicious", help="directory containing malware code")
parser.add_argument("clean", help="directory containing clean code")
args = parser.parse_args()

out = Path("model")
encoder_epochs = 6
lcm_epochs = 40
detector_epochs = 15
data = out / "concepts.jsonl"
manifest = out / "audit" / "manifest.json"
tokenizer = out / "tokenizer" / "tokenizer.json"
embeddings = out / "embeddings"
out.mkdir(parents=True, exist_ok=True)

write_concepts([(args.malicious, 1), (args.clean, 0)], data)

run_audit(data, out / "audit")
run_tokenizer_stage(data, manifest, out / "tokenizer", vocab_size=16000)

common = {"seed": 42, "device": "auto", "precision": "bf16"}

train_autoencoder({
    **common,
    "data": {
        "concepts_path": str(data),
        "manifest_path": str(manifest),
        "tokenizer_path": str(tokenizer),
    },
    "model": {"preset": "small", "bottleneck_dim": 1024, "max_len": 512},
    "dae": {"mask_prob": 0.20, "span_delete_prob": 0.10, "shuffle_prob": 0.15},
    "loss_weights": {"stage1": {"ce_recon": 1.0, "dae": 1.0, "mse_align": 0.0, "desc": 0.0}},
    "training": {
        "stage1_epochs": encoder_epochs,
        "stage2_epochs": 0,
        "batch_size": 32,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "warmup_steps": 1000,
        "grad_clip": 1.0,
    },
    "output_dir": str(out / "ae"),
})

embed_corpus(data, out / "ae" / "checkpoint_best.pt", embeddings, tokenizer_path=tokenizer, batch_size=128)

sequences = {
    "embeddings_dir": str(embeddings),
    "manifest_path": str(manifest),
    "max_concepts": 128,
}

train_lcm({
    **common,
    "data": sequences,
    "model": {
        "variant": "base",
        "preset": "small",
        "concept_dim": 1024,
        "ffn_type": "swiglu",
        "norm_type": "rms",
        "dropout": 0.1,
    },
    "training": {
        "batch_size": 16,
        "epochs": lcm_epochs,
        "lr": 4e-4,
        "weight_decay": 0.1,
        "adam_betas": [0.9, 0.95],
        "adam_eps": 1e-5,
        "warmup_steps": 50,
        "grad_clip": 25.0,
    },
    "output_dir": str(out / "lcm_base"),
})

train_detector({
    **common,
    "data": {**sequences, "lcm_checkpoint": str(out / "lcm_base" / "checkpoint_best.pt")},
    "detector": {
        "pooling": "attention",
        "hidden_dim": 256,
        "dropout": 0.1,
        "loss_type": "focal",
        "focal_gamma": 2.0,
        "aux_lcm_weight": 1.0,
        "det_loss_weight": 0.25,
        "unfreeze_top_layers": 1,
        "calibration": "temperature",
        "target_fprs": [0.001, 0.01],
    },
    "training": {
        "batch_size": 16,
        "epochs": detector_epochs,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
    },
    "output_dir": str(out / "detect"),
})

print(f"Done. Model saved in {out.resolve()}")
