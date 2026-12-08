from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from codelcm.lcm.base_lcm import BaseLCM, LCMConfig
from codelcm.lcm.detector import (
    DetectorConfig,
    LCMDetector,
    ScoreCalibrator,
    choose_threshold_for_fpr,
    compute_detection_loss,
)
from codelcm.lcm.sequence import (
    ConceptSequence,
    RobustConceptScaler,
    load_concept_sequences,
)
from codelcm.lcm.two_tower_lcm import DiffusionConfig, TwoTowerLCM, TwoTowerLCMConfig
from codelcm.utils.repro import (
    count_parameters,
    get_autocast_dtype,
    get_peak_memory_gb,
    resolve_device,
    set_global_seed,
    write_run_artifacts,
)


class ConceptSequenceDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        sequences: list[ConceptSequence],
        scaler: RobustConceptScaler,
        max_concepts: int = 128,
        eot_vec: np.ndarray | None = None,
        shuffle_order: bool = False,
        seed: int = 42,
    ) -> None:
        self.sequences = sequences
        self.scaler = scaler
        self.max_concepts = max_concepts
        self.eot_vec = eot_vec
        self.shuffle_order = shuffle_order
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq = self.sequences[idx]
        emb = seq.embeddings.copy()
        if self.shuffle_order and emb.shape[0] > 1:
            perm = self.rng.permutation(emb.shape[0])
            emb = emb[perm]

        if self.eot_vec is not None:
            emb = emb[: self.max_concepts - 1]
            emb = np.concatenate([emb, self.eot_vec[None, :]], axis=0)
        else:
            emb = emb[: self.max_concepts]

        norm_emb = self.scaler.transform_np(emb)
        return {
            "doc_id": seq.doc_id,
            "z_seq": norm_emb,
            "label": -1 if seq.label is None else int(seq.label),
        }


def _collate_sequences(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_len = max(b["z_seq"].shape[0] for b in batch)
    dim = batch[0]["z_seq"].shape[1]
    z_out = torch.zeros((len(batch), max_len, dim), dtype=torch.float32)
    pad_mask = torch.ones((len(batch), max_len), dtype=torch.bool)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

    for i, b in enumerate(batch):
        length = b["z_seq"].shape[0]
        z_out[i, :length, :] = torch.from_numpy(b["z_seq"])
        pad_mask[i, :length] = False

    return {
        "doc_ids": [b["doc_id"] for b in batch],
        "z_seq": z_out,
        "pad_mask": pad_mask,
        "labels": labels,
    }


def build_lcm_from_checkpoint(
    ckpt: dict[str, Any], device: torch.device
) -> tuple[BaseLCM | TwoTowerLCM, RobustConceptScaler]:
    variant = str(ckpt.get("variant", "base"))
    lcm_cfg = LCMConfig.from_dict(ckpt["lcm_config"])
    model: BaseLCM | TwoTowerLCM
    if variant == "two_tower":
        diff_cfg = DiffusionConfig(**ckpt["diffusion_config"])
        tt_cfg = TwoTowerLCMConfig(
            lcm=lcm_cfg,
            diffusion=diff_cfg,
            denoiser_layers=int(ckpt.get("denoiser_layers", 4)),
        )
        model = TwoTowerLCM(tt_cfg).to(device)
    else:
        model = BaseLCM(lcm_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    scaler = RobustConceptScaler.from_state_dict(ckpt["scaler_state"])
    return model, scaler


def train_lcm(config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    set_global_seed(seed)
    device = resolve_device(str(config.get("device", "auto")))
    amp_dtype = get_autocast_dtype(str(config.get("precision", "bf16")), device)

    data_cfg = config["data"]
    embed_dir = Path(data_cfg["embeddings_dir"])
    manifest_path = Path(data_cfg["manifest_path"])
    max_concepts = int(data_cfg.get("max_concepts", 128))

    by_split, eot_vec = load_concept_sequences(embed_dir, manifest_path)
    train_seqs = by_split["train"]
    val_seqs = by_split["val"] or train_seqs[: max(1, len(train_seqs) // 5)]
    if not train_seqs:
        raise ValueError("No training document sequences found in embeddings_dir.")

    train_mat = np.concatenate([s.embeddings for s in train_seqs], axis=0)
    scaler = RobustConceptScaler().fit(train_mat, seed=seed)

    m_cfg = config["model"]
    variant = str(m_cfg.get("variant", "base"))
    concept_dim = int(m_cfg.get("concept_dim", train_mat.shape[1]))
    lcm_cfg = LCMConfig.from_preset(
        str(m_cfg.get("preset", "small")),
        concept_dim=concept_dim,
        max_concepts=max_concepts,
        gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
    )
    for k in ("d_model", "n_layers", "n_heads", "ffn_inner_dim"):
        if m_cfg.get(k) is not None:
            setattr(lcm_cfg, k, int(m_cfg[k]))
    for k in (
        "dropout",
        "attention_dropout",
        "frontend_dropout",
        "final_dropout",
        "ffn_inner_dropout",
        "rope_theta",
    ):
        if m_cfg.get(k) is not None:
            setattr(lcm_cfg, k, float(m_cfg[k]))
    for k in ("ffn_type", "norm_type"):
        if m_cfg.get(k) is not None:
            setattr(lcm_cfg, k, str(m_cfg[k]))
    for k in ("mha_output_proj_bias", "scale_embeddings", "weight_normalization"):
        if m_cfg.get(k) is not None:
            setattr(lcm_cfg, k, bool(m_cfg[k]))

    model: BaseLCM | TwoTowerLCM
    diff_cfg: DiffusionConfig | None = None
    denoiser_layers = int(m_cfg.get("denoiser_layers", 4))
    if variant == "two_tower":
        d_raw = dict(m_cfg.get("diffusion", {}))
        d_raw.setdefault("max_concepts", max_concepts)
        diff_cfg = DiffusionConfig(**d_raw)
        model = TwoTowerLCM(
            TwoTowerLCMConfig(lcm=lcm_cfg, diffusion=diff_cfg, denoiser_layers=denoiser_layers)
        ).to(device)
    elif variant == "base":
        model = BaseLCM(lcm_cfg).to(device)
    else:
        raise ValueError(f"Unknown LCM variant '{variant}'; expected 'base' or 'two_tower'")

    t_cfg = config["training"]
    batch_size = int(t_cfg.get("batch_size", 16))
    epochs = int(t_cfg.get("epochs", 20))

    lr = float(t_cfg.get("lr", 4e-4))
    wd = float(t_cfg.get("weight_decay", 0.1))
    warmup = int(t_cfg.get("warmup_steps", 50))
    grad_clip = float(t_cfg.get("grad_clip", 25.0))
    betas_raw = t_cfg.get("adam_betas", [0.9, 0.95])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    adam_eps = float(t_cfg.get("adam_eps", 1e-5))

    train_ds = ConceptSequenceDataset(
        train_seqs, scaler, max_concepts=max_concepts, eot_vec=eot_vec
    )
    val_ds = ConceptSequenceDataset(val_seqs, scaler, max_concepts=max_concepts, eot_vec=eot_vec)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_sequences
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_sequences
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=wd, betas=betas, eps=adam_eps
    )
    total_steps = max(1, epochs * len(train_loader))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

    out_dir = Path(config.get("output_dir", f"artifacts/lcm_{variant}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    t0 = time.perf_counter()
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        tr_sum = 0.0
        n_tr = 0
        for batch in train_loader:
            z_seq = batch["z_seq"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                loss = model.compute_loss(z_seq, pad_mask=pad_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            tr_sum += float(loss.item())
            n_tr += 1

        model.eval()
        va_sum = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                z_seq = batch["z_seq"].to(device)
                pad_mask = batch["pad_mask"].to(device)
                va_sum += float(model.compute_loss(z_seq, pad_mask=pad_mask).item())
                n_va += 1

        tr_loss = tr_sum / max(1, n_tr)
        va_loss = va_sum / max(1, n_va)
        history.append({"epoch": float(epoch + 1), "train_loss": tr_loss, "val_loss": va_loss})

        payload: dict[str, Any] = {
            "kind": "lcm",
            "variant": variant,
            "epoch": epoch + 1,
            "best_val_loss": min(best_val_loss, va_loss),
            "lcm_config": asdict(lcm_cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
        }
        if diff_cfg is not None:
            payload["diffusion_config"] = asdict(diff_cfg)
            payload["denoiser_layers"] = denoiser_layers

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(payload, out_dir / "checkpoint_best.pt")
        if (epoch + 1) % int(t_cfg.get("checkpoint_every_epochs", 5)) == 0 or epoch + 1 == epochs:
            torch.save(payload, out_dir / "checkpoint_last.pt")

    elapsed = time.perf_counter() - t0
    metrics: dict[str, Any] = {
        "stage": "train-lcm",
        "variant": variant,
        "best_val_loss": round(best_val_loss, 6),
        "train_seconds": round(elapsed, 3),
        "params": count_parameters(model),
        "memory": get_peak_memory_gb(device),
        "history": history,
    }
    manifest = {
        "stage": "train-lcm",
        "variant": variant,
        "embeddings_dir": str(embed_dir),
        "seed": seed,
        "scaler_fit_split": "train_only",
    }
    write_run_artifacts(out_dir, config, manifest, metrics)
    return metrics


def train_detector(config: dict[str, Any], *, shuffle_order: bool = False) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    set_global_seed(seed)
    device = resolve_device(str(config.get("device", "auto")))
    amp_dtype = get_autocast_dtype(str(config.get("precision", "bf16")), device)

    data_cfg = config["data"]
    embed_dir = Path(data_cfg["embeddings_dir"])
    manifest_path = Path(data_cfg["manifest_path"])
    lcm_ckpt_path = Path(data_cfg["lcm_checkpoint"])
    max_concepts = int(data_cfg.get("max_concepts", 128))

    ckpt = torch.load(lcm_ckpt_path, map_location=device, weights_only=False)
    lcm, scaler = build_lcm_from_checkpoint(ckpt, device)

    by_split, _ = load_concept_sequences(embed_dir, manifest_path)
    train_seqs = [s for s in by_split["train"] if s.label is not None]
    val_seqs = [s for s in by_split["val"] if s.label is not None]
    if not train_seqs:
        raise ValueError("No labeled training documents found for train-detect.")
    if not val_seqs:
        val_seqs = train_seqs[: max(1, len(train_seqs) // 5)]

    d_cfg = config["detector"]
    det_cfg = DetectorConfig(
        d_model=lcm.config.d_model,
        pooling=str(d_cfg.get("pooling", "attention")),
        hidden_dim=int(d_cfg.get("hidden_dim", 256)),
        dropout=float(d_cfg.get("dropout", 0.1)),
        loss_type=str(d_cfg.get("loss_type", "focal")),
        focal_gamma=float(d_cfg.get("focal_gamma", 2.0)),
        det_loss_weight=float(d_cfg.get("det_loss_weight", 0.25)),
        aux_lcm_weight=float(d_cfg.get("aux_lcm_weight", 1.0)),
        unfreeze_top_layers=int(d_cfg.get("unfreeze_top_layers", 1)),
    )
    detector = LCMDetector(lcm, det_cfg).to(device)

    n_pos = sum(1 for s in train_seqs if s.label == 1)
    n_neg = sum(1 for s in train_seqs if s.label == 0)
    pos_weight = float(n_neg) / float(max(1, n_pos))

    t_cfg = config["training"]
    batch_size = int(t_cfg.get("batch_size", 16))
    epochs = int(t_cfg.get("epochs", 15))
    lr = float(t_cfg.get("lr", 1e-4))
    wd = float(t_cfg.get("weight_decay", 0.01))
    grad_clip = float(t_cfg.get("grad_clip", 1.0))

    train_ds = ConceptSequenceDataset(
        train_seqs, scaler, max_concepts=max_concepts, shuffle_order=shuffle_order, seed=seed
    )
    val_ds = ConceptSequenceDataset(
        val_seqs, scaler, max_concepts=max_concepts, shuffle_order=shuffle_order, seed=seed + 1
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=_collate_sequences
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=_collate_sequences
    )

    trainable_params = [p for p in detector.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)

    out_dir = Path(config.get("output_dir", "artifacts/detect"))
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_val_logits = np.zeros(len(val_seqs), dtype=np.float64)
    best_val_labels = np.array([int(s.label or 0) for s in val_seqs], dtype=np.int64)
    t0 = time.perf_counter()
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        detector.train()
        tr_sum = 0.0
        n_tr = 0
        for batch in train_loader:
            z_seq = batch["z_seq"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None
            ):
                out = detector(z_seq, pad_mask=pad_mask)
                det_loss = compute_detection_loss(
                    out["logits"],
                    labels,
                    loss_type=det_cfg.loss_type,
                    pos_weight=pos_weight,
                    focal_gamma=det_cfg.focal_gamma,
                )
                loss = det_cfg.det_loss_weight * det_loss
                if det_cfg.aux_lcm_weight > 0.0 and det_cfg.unfreeze_top_layers > 0:
                    aux_loss = detector.lcm.compute_loss(z_seq, pad_mask=pad_mask)
                    if isinstance(detector.lcm, BaseLCM):
                        aux_loss = aux_loss / float(detector.lcm.config.concept_dim)
                    loss = loss + det_cfg.aux_lcm_weight * aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()
            tr_sum += float(det_loss.item())
            n_tr += 1

        detector.eval()
        va_logits_list: list[np.ndarray] = []
        va_labels_list: list[np.ndarray] = []
        va_loss_sum = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in val_loader:
                z_seq = batch["z_seq"].to(device)
                pad_mask = batch["pad_mask"].to(device)
                labels = batch["labels"].to(device)
                out = detector(z_seq, pad_mask=pad_mask)
                v_loss = compute_detection_loss(
                    out["logits"],
                    labels,
                    loss_type=det_cfg.loss_type,
                    pos_weight=pos_weight,
                    focal_gamma=det_cfg.focal_gamma,
                )
                va_loss_sum += float(v_loss.item())
                n_va += 1
                va_logits_list.append(out["logits"].detach().cpu().numpy())
                va_labels_list.append(labels.detach().cpu().numpy())

        tr_loss = tr_sum / max(1, n_tr)
        va_loss = va_loss_sum / max(1, n_va)
        history.append(
            {"epoch": float(epoch + 1), "train_det_loss": tr_loss, "val_det_loss": va_loss}
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_logits = np.concatenate(va_logits_list, axis=0).astype(np.float64)
            best_val_labels = np.concatenate(va_labels_list, axis=0).astype(np.int64)
            payload: dict[str, Any] = {
                "kind": "detector",
                "variant": ckpt.get("variant", "base"),
                "lcm_config": ckpt["lcm_config"],
                "detector_config": asdict(det_cfg),
                "detector_state_dict": detector.state_dict(),
                "scaler_state": scaler.state_dict(),
                "shuffle_order": shuffle_order,
            }
            if "diffusion_config" in ckpt:
                payload["diffusion_config"] = ckpt["diffusion_config"]
                payload["denoiser_layers"] = ckpt.get("denoiser_layers", 4)
            torch.save(payload, out_dir / "checkpoint_best.pt")

    cal_method = str(d_cfg.get("calibration", "temperature"))
    calibrator = ScoreCalibrator(method=cal_method).fit(best_val_logits, best_val_labels)
    cal_val_scores = calibrator.predict_proba(best_val_logits)

    target_fprs = [float(x) for x in d_cfg.get("target_fprs", [0.001, 0.01])]
    thresholds: dict[str, float] = {}
    for fpr in target_fprs:
        thresholds[f"fpr_{fpr:g}"] = round(
            choose_threshold_for_fpr(cal_val_scores, best_val_labels, fpr), 6
        )

    calibration_artifact = {
        "calibrator": calibrator.state_dict(),
        "thresholds": thresholds,
        "default_threshold": thresholds.get("fpr_0.01", 0.5),
        "threshold_split": "val_only",
    }
    with (out_dir / "calibration.json").open("w", encoding="utf-8") as f:
        json.dump(calibration_artifact, f, indent=2, sort_keys=True)

    elapsed = time.perf_counter() - t0
    metrics: dict[str, Any] = {
        "stage": "train-detect",
        "shuffle_order": shuffle_order,
        "best_val_det_loss": round(best_val_loss, 6),
        "calibration_method": cal_method,
        "thresholds": thresholds,
        "train_seconds": round(elapsed, 3),
        "params": count_parameters(detector),
        "memory": get_peak_memory_gb(device),
        "history": history,
    }
    manifest = {
        "stage": "train-detect",
        "lcm_checkpoint": str(lcm_ckpt_path),
        "seed": seed,
        "threshold_split": "val_only",
    }
    write_run_artifacts(out_dir, config, manifest, metrics)
    return metrics
