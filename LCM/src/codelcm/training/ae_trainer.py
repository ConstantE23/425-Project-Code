from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from codelcm.data.schema import ConceptRecord, load_concepts_jsonl
from codelcm.lcm.sequence import EOT_TEXT
from codelcm.models.autoencoder import (
    AutoencoderLossWeights,
    ConceptAutoencoder,
    corrupt_token_sequence,
)
from codelcm.models.decoder import DecoderConfig
from codelcm.models.encoder import ConceptEncoder, EncoderConfig
from codelcm.teacher.sonar_teacher import load_teacher_cache
from codelcm.tokenizer.bpe import CodeTokenizer
from codelcm.utils.repro import (
    count_parameters,
    get_autocast_dtype,
    get_peak_memory_gb,
    resolve_device,
    set_global_seed,
    sha256_file,
    write_run_artifacts,
)


def _cosine_lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


class ConceptTokenDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: list[ConceptRecord],
        tokenizer: CodeTokenizer,
        max_len: int,
        *,
        teacher_embs: np.ndarray | None = None,
        teacher_idx: dict[str, int] | None = None,
        dae_cfg: dict[str, float] | None = None,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.teacher_embs = teacher_embs
        self.teacher_idx = teacher_idx or {}
        self.dae_cfg = dae_cfg
        self.rng = random.Random(seed)
        self.special_ids = {
            tokenizer.pad_id,
            tokenizer.bos_id,
            tokenizer.eos_id,
            tokenizer.mask_id,
            tokenizer.desc_id,
        }
        for mod in tokenizer.modalities:
            mid = tokenizer.modality_id(mod)
            if mid is not None:
                self.special_ids.add(mid)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        clean_ids = self.tokenizer.encode(rec.text, modality=rec.modality, max_len=self.max_len)
        noisy_ids: list[int] | None = None
        if self.dae_cfg is not None:
            noisy_ids = corrupt_token_sequence(
                clean_ids,
                mask_id=self.tokenizer.mask_id,
                special_ids=self.special_ids,
                mask_prob=float(self.dae_cfg.get("mask_prob", 0.20)),
                span_delete_prob=float(self.dae_cfg.get("span_delete_prob", 0.10)),
                shuffle_prob=float(self.dae_cfg.get("shuffle_prob", 0.15)),
                rng=self.rng,
            )

        t_vec: np.ndarray | None = None
        if self.teacher_embs is not None and rec.concept_id in self.teacher_idx:
            t_vec = self.teacher_embs[self.teacher_idx[rec.concept_id]]

        desc_ids: list[int] | None = None
        if rec.description:
            desc_ids = self.tokenizer.encode(rec.description, max_len=self.max_len, mode="describe")

        return {
            "concept_id": rec.concept_id,
            "clean_ids": clean_ids,
            "noisy_ids": noisy_ids,
            "teacher_vec": t_vec,
            "desc_ids": desc_ids,
        }


def _pad_id_batch(seqs: list[list[int]], pad_id: int) -> torch.Tensor:
    max_t = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_t), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def _collate_concepts(
    batch: list[dict[str, Any]], pad_id: int, bottleneck_dim: int
) -> dict[str, Any]:
    clean_ids = _pad_id_batch([b["clean_ids"] for b in batch], pad_id)
    has_noisy = any(b["noisy_ids"] is not None for b in batch)
    noisy_ids = (
        _pad_id_batch([b["noisy_ids"] or b["clean_ids"] for b in batch], pad_id)
        if has_noisy
        else None
    )

    t_mask = torch.tensor([b["teacher_vec"] is not None for b in batch], dtype=torch.bool)
    t_vecs = torch.zeros((len(batch), bottleneck_dim), dtype=torch.float32)
    for i, b in enumerate(batch):
        if b["teacher_vec"] is not None:
            t_vecs[i] = torch.from_numpy(b["teacher_vec"])

    d_mask = torch.tensor([b["desc_ids"] is not None for b in batch], dtype=torch.bool)
    if bool(d_mask.any()):
        desc_seqs = [
            b["desc_ids"] if b["desc_ids"] is not None else [pad_id, pad_id] for b in batch
        ]
        desc_ids: torch.Tensor | None = _pad_id_batch(desc_seqs, pad_id)
    else:
        desc_ids = None

    return {
        "concept_ids": [b["concept_id"] for b in batch],
        "clean_ids": clean_ids,
        "noisy_ids": noisy_ids,
        "teacher_z": t_vecs,
        "teacher_mask": t_mask,
        "desc_ids": desc_ids,
        "desc_mask": d_mask,
    }


def _load_split_records(
    concepts_path: Path, manifest_path: Path
) -> tuple[list[ConceptRecord], list[ConceptRecord], dict[str, Any]]:
    records = load_concepts_jsonl(concepts_path)
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest: dict[str, Any] = json.load(f)
    doc_splits: dict[str, str] = manifest["doc_splits"]
    train_recs = [r for r in records if doc_splits.get(r.doc_id) == "train"]
    val_recs = [r for r in records if doc_splits.get(r.doc_id) == "val"]
    return train_recs, val_recs, manifest


def train_align(config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    set_global_seed(seed)
    device = resolve_device(str(config.get("device", "auto")))
    amp_dtype = get_autocast_dtype(str(config.get("precision", "bf16")), device)

    data_cfg = config["data"]
    concepts_path = Path(data_cfg["concepts_path"])
    manifest_path = Path(data_cfg["manifest_path"])
    tokenizer_path = Path(data_cfg["tokenizer_path"])
    teacher_emb_path = Path(data_cfg["teacher_cache_path"])
    teacher_idx_path = Path(data_cfg["teacher_index_path"])

    train_recs, val_recs, src_manifest = _load_split_records(concepts_path, manifest_path)
    tokenizer = CodeTokenizer.load(tokenizer_path)
    teacher_embs, teacher_idx = load_teacher_cache(teacher_emb_path, teacher_idx_path)

    train_recs = [r for r in train_recs if r.concept_id in teacher_idx]
    val_recs = [r for r in val_recs if r.concept_id in teacher_idx]
    if not train_recs:
        raise ValueError("No training records have cached teacher embeddings for train-align.")

    m_cfg = config["model"]
    enc_cfg = EncoderConfig.from_preset(
        str(m_cfg.get("preset", "base")),
        vocab_size=tokenizer.vocab_size,
        bottleneck_dim=int(m_cfg.get("bottleneck_dim", 1024)),
        max_len=int(m_cfg.get("max_len", 512)),
        pooling=str(m_cfg.get("pooling", "attention")),
        l2_normalize=bool(m_cfg.get("l2_normalize", True)),
        pad_id=tokenizer.pad_id,
        gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
    )
    for override_key in ("d_model", "n_layers", "n_heads"):
        if override_key in m_cfg and m_cfg[override_key] is not None:
            setattr(enc_cfg, override_key, int(m_cfg[override_key]))

    encoder = ConceptEncoder(enc_cfg).to(device)
    t_cfg = config["training"]
    batch_size = int(t_cfg.get("batch_size", 32))
    epochs = int(t_cfg.get("epochs", 10))
    lr = float(t_cfg.get("lr", 3e-4))
    wd = float(t_cfg.get("weight_decay", 0.01))
    warmup = int(t_cfg.get("warmup_steps", 100))
    grad_clip = float(t_cfg.get("grad_clip", 1.0))

    train_ds = ConceptTokenDataset(
        train_recs,
        tokenizer,
        enc_cfg.max_len,
        teacher_embs=teacher_embs,
        teacher_idx=teacher_idx,
        seed=seed,
    )
    val_ds = ConceptTokenDataset(
        val_recs or train_recs[: max(1, len(train_recs) // 5)],
        tokenizer,
        enc_cfg.max_len,
        teacher_embs=teacher_embs,
        teacher_idx=teacher_idx,
        seed=seed,
    )
    collate = lambda b: _collate_concepts(b, tokenizer.pad_id, enc_cfg.bottleneck_dim)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=wd)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _cosine_lr_lambda(s, warmup, total_steps)
    )

    start_epoch = 0
    best_val_loss = float("inf")
    resume_from = t_cfg.get("resume_from")
    if resume_from and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt["encoder_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    out_dir = Path(config.get("output_dir", "artifacts/align"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    history: list[dict[str, float]] = []

    for epoch in range(start_epoch, epochs):
        encoder.train()
        train_loss_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            ids = batch["clean_ids"].to(device)
            tgt = batch["teacher_z"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                z = encoder(ids)
                loss = F.mse_loss(z, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            train_loss_sum += float(loss.item())
            n_batches += 1

        encoder.eval()
        val_loss_sum = 0.0
        val_cos_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                ids = batch["clean_ids"].to(device)
                tgt = batch["teacher_z"].to(device)
                z = encoder(ids)
                val_loss_sum += float(F.mse_loss(z, tgt).item())
                val_cos_sum += float(F.cosine_similarity(z, tgt, dim=-1).mean().item())
                val_batches += 1

        tr_loss = train_loss_sum / max(1, n_batches)
        va_loss = val_loss_sum / max(1, val_batches)
        va_cos = val_cos_sum / max(1, val_batches)
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_mse": tr_loss,
                "val_mse": va_loss,
                "val_cosine": va_cos,
            }
        )

        payload = {
            "kind": "align_encoder",
            "epoch": epoch + 1,
            "best_val_loss": min(best_val_loss, va_loss),
            "encoder_config": asdict(enc_cfg),
            "encoder_state_dict": encoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "tokenizer_path": str(tokenizer_path),
        }
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(payload, out_dir / "checkpoint_best.pt")
        if (epoch + 1) % int(t_cfg.get("checkpoint_every_epochs", 2)) == 0 or epoch + 1 == epochs:
            torch.save(payload, out_dir / "checkpoint_last.pt")

    elapsed = time.perf_counter() - t0
    metrics: dict[str, Any] = {
        "stage": "train-align",
        "best_val_mse": round(best_val_loss, 6),
        "final_val_cosine": round(history[-1]["val_cosine"], 6) if history else 0.0,
        "train_seconds": round(elapsed, 3),
        "params": count_parameters(encoder),
        "memory": get_peak_memory_gb(device),
        "history": history,
    }
    manifest = {
        "stage": "train-align",
        "dataset_sha256": sha256_file(concepts_path),
        "source_manifest": src_manifest.get("split_strategy"),
        "seed": seed,
    }
    write_run_artifacts(out_dir, config, manifest, metrics)
    return metrics


def train_autoencoder(config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    set_global_seed(seed)
    device = resolve_device(str(config.get("device", "auto")))
    amp_dtype = get_autocast_dtype(str(config.get("precision", "bf16")), device)

    data_cfg = config["data"]
    concepts_path = Path(data_cfg["concepts_path"])
    manifest_path = Path(data_cfg["manifest_path"])
    tokenizer_path = Path(data_cfg["tokenizer_path"])

    train_recs, val_recs, src_manifest = _load_split_records(concepts_path, manifest_path)
    tokenizer = CodeTokenizer.load(tokenizer_path)

    teacher_embs: np.ndarray | None = None
    teacher_idx: dict[str, int] = {}
    if data_cfg.get("teacher_cache_path") and data_cfg.get("teacher_index_path"):
        t_emb_p = Path(data_cfg["teacher_cache_path"])
        t_idx_p = Path(data_cfg["teacher_index_path"])
        if t_emb_p.exists() and t_idx_p.exists():
            teacher_embs, teacher_idx = load_teacher_cache(t_emb_p, t_idx_p)

    m_cfg = config["model"]
    preset = str(m_cfg.get("preset", "base"))
    enc_cfg = EncoderConfig.from_preset(
        preset,
        vocab_size=tokenizer.vocab_size,
        bottleneck_dim=int(m_cfg.get("bottleneck_dim", 1024)),
        max_len=int(m_cfg.get("max_len", 512)),
        pooling=str(m_cfg.get("pooling", "attention")),
        l2_normalize=bool(m_cfg.get("l2_normalize", False)),
        pad_id=tokenizer.pad_id,
        gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
    )
    dec_cfg = DecoderConfig.from_preset(
        preset,
        vocab_size=tokenizer.vocab_size,
        bottleneck_dim=int(m_cfg.get("bottleneck_dim", 1024)),
        max_len=int(m_cfg.get("max_len", 512)),
        pad_id=tokenizer.pad_id,
        gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
    )
    if m_cfg.get("d_model") is not None:
        enc_cfg.d_model = int(m_cfg["d_model"])
        dec_cfg.d_model = int(m_cfg["d_model"])
    if m_cfg.get("n_heads") is not None:
        enc_cfg.n_heads = int(m_cfg["n_heads"])
        dec_cfg.n_heads = int(m_cfg["n_heads"])
    if m_cfg.get("enc_layers") is not None:
        enc_cfg.n_layers = int(m_cfg["enc_layers"])
    if m_cfg.get("dec_layers") is not None:
        dec_cfg.n_layers = int(m_cfg["dec_layers"])

    model = ConceptAutoencoder(enc_cfg, dec_cfg).to(device)
    dae_cfg = config.get("dae", {"mask_prob": 0.20, "span_delete_prob": 0.10, "shuffle_prob": 0.15})

    t_cfg = config["training"]
    batch_size = int(t_cfg.get("batch_size", 32))
    stage1_epochs = int(t_cfg.get("stage1_epochs", 10))
    stage2_epochs = int(t_cfg.get("stage2_epochs", 0))
    total_epochs = stage1_epochs + stage2_epochs
    lr = float(t_cfg.get("lr", 3e-4))
    wd = float(t_cfg.get("weight_decay", 0.01))
    warmup = int(t_cfg.get("warmup_steps", 100))
    grad_clip = float(t_cfg.get("grad_clip", 1.0))

    train_ds = ConceptTokenDataset(
        train_recs,
        tokenizer,
        enc_cfg.max_len,
        teacher_embs=teacher_embs,
        teacher_idx=teacher_idx,
        dae_cfg=dae_cfg,
        seed=seed,
    )
    val_ds = ConceptTokenDataset(
        val_recs or train_recs[: max(1, len(train_recs) // 5)],
        tokenizer,
        enc_cfg.max_len,
        teacher_embs=teacher_embs,
        teacher_idx=teacher_idx,
        dae_cfg=None,
        seed=seed,
    )
    collate = lambda b: _collate_concepts(b, tokenizer.pad_id, enc_cfg.bottleneck_dim)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

    lw_cfg = config.get("loss_weights", {})
    w_stage1 = AutoencoderLossWeights(
        **lw_cfg.get("stage1", {"ce_recon": 1.0, "dae": 1.0, "mse_align": 0.0, "desc": 0.0})
    )
    w_stage2 = AutoencoderLossWeights(
        **lw_cfg.get("stage2", {"ce_recon": 1.0, "dae": 0.5, "mse_align": 1.0, "desc": 0.5})
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = max(1, total_epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _cosine_lr_lambda(s, warmup, total_steps)
    )

    start_epoch = 0
    best_val_loss = float("inf")
    resume_from = t_cfg.get("resume_from")
    if resume_from and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    out_dir = Path(config.get("output_dir", "artifacts/ae"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    history: list[dict[str, float]] = []

    log_every = int(t_cfg.get("log_every_steps", 0))
    step_log = (out_dir / "steps.jsonl").open("w", encoding="utf-8") if log_every > 0 else None
    win: list[tuple[float, float, float, float, int]] = []
    ema: float | None = None
    global_step = start_epoch * len(train_loader)

    for epoch in range(start_epoch, total_epochs):
        stage = 1 if epoch < stage1_epochs else 2
        weights = w_stage1 if stage == 1 else w_stage2
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0

        for batch in train_loader:
            clean_ids = batch["clean_ids"].to(device)
            noisy_ids = batch["noisy_ids"].to(device) if batch["noisy_ids"] is not None else None
            teacher_z = batch["teacher_z"].to(device)
            teacher_mask = batch["teacher_mask"].to(device)
            desc_ids = batch["desc_ids"].to(device) if batch["desc_ids"] is not None else None
            desc_mask = batch["desc_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                losses = model.compute_losses(
                    clean_ids=clean_ids,
                    noisy_ids=noisy_ids,
                    weights=weights,
                    teacher_z=teacher_z,
                    teacher_mask=teacher_mask,
                    desc_ids=desc_ids,
                    desc_mask=desc_mask,
                )
                loss = losses["total"]
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            loss_val = float(loss.item())
            tr_loss_sum += loss_val
            n_tr += 1
            global_step += 1
            if step_log is not None:
                gn = float(grad_norm.item())
                win.append(
                    (
                        loss_val,
                        float(losses.get("ce_recon", loss).item()),
                        float(losses.get("dae", loss).item()),
                        gn,
                        int(clean_ids.shape[1]),
                    )
                )
                spike = ema is not None and (loss_val > 1.5 * ema or not math.isfinite(gn))
                if spike:
                    step_log.write(
                        json.dumps(
                            {
                                "event": "spike",
                                "step": global_step,
                                "epoch": epoch + 1,
                                "loss": loss_val,
                                "ema": ema,
                                "grad_norm": gn,
                                "lr": scheduler.get_last_lr()[0],
                                "seq_len": int(clean_ids.shape[1]),
                                "concept_ids": batch["concept_ids"],
                            }
                        )
                        + "\n"
                    )
                ema = loss_val if ema is None else 0.98 * ema + 0.02 * loss_val
                if global_step % log_every == 0:
                    cols = list(zip(*win))
                    step_log.write(
                        json.dumps(
                            {
                                "step": global_step,
                                "epoch": epoch + 1,
                                "lr": scheduler.get_last_lr()[0],
                                "loss": sum(cols[0]) / len(win),
                                "ce_recon": sum(cols[1]) / len(win),
                                "dae": sum(cols[2]) / len(win),
                                "grad_norm_mean": sum(cols[3]) / len(win),
                                "grad_norm_max": max(cols[3]),
                                "seq_len_max": max(cols[4]),
                                "param_rms": float(
                                    torch.sqrt(
                                        sum((p.detach().float() ** 2).sum() for p in model.parameters())
                                        / sum(p.numel() for p in model.parameters())
                                    ).item()
                                ),
                            }
                        )
                        + "\n"
                    )
                    step_log.flush()
                    win.clear()

        model.eval()
        va_loss_sum = 0.0
        correct_tokens = 0
        total_tokens = 0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                clean_ids = batch["clean_ids"].to(device)
                z = model.encode(clean_ids)
                logits = model.decode(z, clean_ids[:, :-1], mode="recon")
                tgt = clean_ids[:, 1:]
                ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    ignore_index=tokenizer.pad_id,
                )
                va_loss_sum += float(ce.item())
                n_va += 1

                preds = logits.argmax(dim=-1)
                non_pad = tgt.ne(tokenizer.pad_id)
                correct_tokens += int((preds.eq(tgt) & non_pad).sum().item())
                total_tokens += int(non_pad.sum().item())

        tr_loss = tr_loss_sum / max(1, n_tr)
        va_loss = va_loss_sum / max(1, n_va)
        va_acc = float(correct_tokens) / float(max(1, total_tokens))
        history.append(
            {
                "epoch": float(epoch + 1),
                "stage": float(stage),
                "train_loss": tr_loss,
                "val_recon_ce": va_loss,
                "val_token_acc": va_acc,
            }
        )

        payload = {
            "kind": "autoencoder",
            "epoch": epoch + 1,
            "best_val_loss": min(best_val_loss, va_loss),
            "encoder_config": asdict(enc_cfg),
            "decoder_config": asdict(dec_cfg),
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": model.encoder.state_dict(),
            "decoder_state_dict": model.decoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "tokenizer_path": str(tokenizer_path),
            "safety": config.get("safety", {"restricted_decoder": True}),
        }
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(payload, out_dir / "checkpoint_best.pt")
        if (epoch + 1) % int(
            t_cfg.get("checkpoint_every_epochs", 2)
        ) == 0 or epoch + 1 == total_epochs:
            torch.save(payload, out_dir / "checkpoint_last.pt")

    if step_log is not None:
        step_log.close()
    elapsed = time.perf_counter() - t0
    metrics: dict[str, Any] = {
        "stage": "train-ae",
        "best_val_recon_ce": round(best_val_loss, 6),
        "final_val_token_acc": round(history[-1]["val_token_acc"], 6) if history else 0.0,
        "train_seconds": round(elapsed, 3),
        "params": count_parameters(model),
        "encoder_params": count_parameters(model.encoder),
        "decoder_params": count_parameters(model.decoder),
        "memory": get_peak_memory_gb(device),
        "history": history,
    }
    manifest = {
        "stage": "train-ae",
        "dataset_sha256": sha256_file(concepts_path),
        "source_manifest": src_manifest.get("split_strategy"),
        "seed": seed,
    }
    write_run_artifacts(out_dir, config, manifest, metrics)
    return metrics


@torch.no_grad()
def embed_corpus(
    data_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    *,
    tokenizer_path: Path | None = None,
    batch_size: int = 64,
    device_str: str = "auto",
) -> dict[str, Any]:
    device = resolve_device(device_str)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    enc_cfg = EncoderConfig(**ckpt["encoder_config"])
    encoder = ConceptEncoder(enc_cfg).to(device)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    encoder.eval()

    tok_path = tokenizer_path or Path(ckpt["tokenizer_path"])
    tokenizer = CodeTokenizer.load(tok_path)
    records = load_concepts_jsonl(data_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    all_vecs: list[np.ndarray] = []
    index_rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        seqs = [
            tokenizer.encode(r.text, modality=r.modality, max_len=enc_cfg.max_len) for r in chunk
        ]
        batch_ids = _pad_id_batch(seqs, tokenizer.pad_id).to(device)
        z = encoder(batch_ids).detach().cpu().numpy().astype(np.float32)
        all_vecs.append(z)
        for r in chunk:
            index_rows.append(
                {
                    "doc_id": r.doc_id,
                    "position": r.position,
                    "concept_id": r.concept_id,
                    "label": r.label,
                    "timestamp": r.timestamp,
                    "meta": r.meta,
                }
            )

    elapsed = max(1e-6, time.perf_counter() - t0)
    embeddings = np.concatenate(all_vecs, axis=0)

    eot_ids = _pad_id_batch(
        [tokenizer.encode(EOT_TEXT, max_len=enc_cfg.max_len)], tokenizer.pad_id
    ).to(device)
    eot_vec = encoder(eot_ids).detach().cpu().numpy().astype(np.float32)[0]

    np.save(out_dir / "embeddings.npy", embeddings)
    np.save(out_dir / "eot_embedding.npy", eot_vec)
    with (out_dir / "index.json").open("w", encoding="utf-8") as f:
        json.dump(index_rows, f, indent=2)

    metrics: dict[str, Any] = {
        "stage": "embed",
        "n_concepts": int(embeddings.shape[0]),
        "dim": int(embeddings.shape[1]),
        "throughput_concepts_per_sec": round(len(records) / elapsed, 2),
        "elapsed_seconds": round(elapsed, 3),
        "memory": get_peak_memory_gb(device),
    }
    manifest = {
        "stage": "embed",
        "dataset_sha256": sha256_file(data_path),
        "checkpoint": str(ckpt_path),
    }
    write_run_artifacts(
        out_dir, {"ckpt": str(ckpt_path), "batch_size": batch_size}, manifest, metrics
    )
    return metrics
