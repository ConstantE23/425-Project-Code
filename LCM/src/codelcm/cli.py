# Run: lcm
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from codelcm import __version__
from codelcm.data.audit import run_audit
from codelcm.data.schema import MissingDataError, load_concepts_jsonl
from codelcm.eval.metrics import (
    evaluate_alignment,
    evaluate_autoencoder,
    evaluate_detection_suite,
    evaluate_lcm_next_concept,
)
from codelcm.lcm.attribution import attribute_document, attribution_sanity_check
from codelcm.lcm.detector import DetectorConfig, LCMDetector, ScoreCalibrator
from codelcm.lcm.sequence import RobustConceptScaler, load_concept_sequences
from codelcm.models.autoencoder import ConceptAutoencoder
from codelcm.models.decoder import DecoderConfig
from codelcm.models.encoder import EncoderConfig
from codelcm.safety import Phase, announce_phase, enforce_offline_env, restrict_decoded_text
from codelcm.teacher.sonar_teacher import check_sonar_availability, load_teacher_cache
from codelcm.tokenizer.bpe import CodeTokenizer, run_tokenizer_stage
from codelcm.training.ae_trainer import embed_corpus, train_align, train_autoencoder
from codelcm.training.lcm_trainer import build_lcm_from_checkpoint, train_detector, train_lcm
from codelcm.utils.repro import (
    bytes_to_gb,
    load_yaml_config,
    resolve_device,
    set_global_seed,
    supports_bf16,
)


DEFAULT_SEED = 42


def _emit(payload: dict[str, Any], as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                print(f"{k}: {json.dumps(v, sort_keys=True)}")
            else:
                print(f"{k}: {v}")


def _cmd_env_check(args: argparse.Namespace) -> int:
    announce_phase(Phase.SETUP, "env-check", quiet=False)
    disk = shutil.disk_usage(Path.cwd())
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else None
    vram_gb = bytes_to_gb(torch.cuda.get_device_properties(0).total_memory) if cuda_avail else 0.0
    sonar_info = check_sonar_availability()

    libs: dict[str, str] = {}
    for pkg in ("torch", "numpy", "tokenizers", "pyarrow", "scikit-learn", "pyyaml", "psutil"):
        try:
            libs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            libs[pkg] = "MISSING"

    fixes: list[str] = []
    if not cuda_avail:
        fixes.append(
            "CUDA GPU not detected; codelcm will run on CPU (slower). "
            "Install CUDA-enabled PyTorch if a GPU is present."
        )
    for pkg, ver in libs.items():
        if ver == "MISSING":
            fixes.append(f"Missing required package '{pkg}': run `pip install -e .` during setup.")
    if not sonar_info["sonar_available"]:
        fixes.append(
            "sonar-space not installed; use frozen sentence-transformers fallback "
            "(`pip install -e '.[teacher]'`) or precompute teacher embeddings on Linux x86_64."
        )

    result = {
        "phase": Phase.SETUP.value,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_supported": supports_bf16(resolve_device("auto")),
        "disk_free_gb": bytes_to_gb(disk.free),
        "disk_total_gb": bytes_to_gb(disk.total),
        "packages": libs,
        "teacher": sonar_info,
        "recommended_fixes": fixes,
    }
    _emit(result)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "info", quiet=False)
    enforce_offline_env()
    dev = resolve_device("auto")
    result = {
        "phase": Phase.PROCESSING.value,
        "codelcm_version": __version__,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(dev),
        "bf16_supported": supports_bf16(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "vram_gb": bytes_to_gb(torch.cuda.get_device_properties(0).total_memory)
        if dev.type == "cuda"
        else 0.0,
    }
    _emit(result)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "audit", quiet=False)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    report = run_audit(Path(args.data), Path(args.out), seed=DEFAULT_SEED)
    _emit(report)
    return 0


def _cmd_tokenizer(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "tokenizer", quiet=False)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    manifest_path = Path(args.manifest) if args.manifest else Path("artifacts/audit/manifest.json")
    summary = run_tokenizer_stage(
        Path(args.data), manifest_path, Path(args.out), vocab_size=args.vocab_size
    )
    _emit(summary)
    return 0


def _cmd_train_align(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "train-align", quiet=False)
    enforce_offline_env()
    cfg = load_yaml_config(Path(args.config))
    metrics = train_align(cfg)
    _emit(metrics)
    return 0


def _cmd_train_ae(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "train-ae", quiet=False)
    enforce_offline_env()
    cfg = load_yaml_config(Path(args.config))
    metrics = train_autoencoder(cfg)
    _emit(metrics)
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "embed", quiet=False)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    data_path = Path(args.data)
    if data_path.is_dir():
        data_path = data_path / "concepts.jsonl"
    tok_p = Path(args.tokenizer) if args.tokenizer else None
    metrics = embed_corpus(
        data_path,
        Path(args.ckpt),
        Path(args.out),
        tokenizer_path=tok_p,
        batch_size=64,
    )
    _emit(metrics)
    return 0


def _cmd_train_lcm(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "train-lcm", quiet=False)
    enforce_offline_env()
    cfg = load_yaml_config(Path(args.config))
    if args.variant:
        cfg.setdefault("model", {})["variant"] = args.variant
    metrics = train_lcm(cfg)
    _emit(metrics)
    return 0


def _cmd_train_detect(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "train-detect", quiet=False)
    enforce_offline_env()
    cfg = load_yaml_config(Path(args.config))
    metrics = train_detector(cfg, shuffle_order=False)
    _emit(metrics)
    return 0


def _load_ae_and_tokenizer(
    ckpt_path: Path, device: torch.device
) -> tuple[ConceptAutoencoder, CodeTokenizer, bool]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    enc_cfg = EncoderConfig(**ckpt["encoder_config"])
    dec_cfg = DecoderConfig(**ckpt["decoder_config"])
    ae = ConceptAutoencoder(enc_cfg, dec_cfg).to(device)
    ae.load_state_dict(ckpt["model_state_dict"])
    ae.eval()
    tokenizer = CodeTokenizer.load(Path(ckpt["tokenizer_path"]))
    restricted = bool(ckpt.get("safety", {}).get("restricted_decoder", True))
    return ae, tokenizer, restricted


def _cmd_scan(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "scan", quiet=True)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    device = resolve_device("auto")

    det_dir = Path(args.detect_dir)
    ckpt = torch.load(det_dir / "checkpoint_best.pt", map_location=device, weights_only=False)
    with (det_dir / "calibration.json").open("r", encoding="utf-8") as f:
        cal_data = json.load(f)

    from codelcm.lcm.base_lcm import BaseLCM, LCMConfig
    from codelcm.lcm.two_tower_lcm import DiffusionConfig, TwoTowerLCM, TwoTowerLCMConfig

    lcm_cfg = LCMConfig.from_dict(ckpt["lcm_config"])
    lcm: BaseLCM | TwoTowerLCM
    if ckpt.get("variant") == "two_tower":
        lcm = TwoTowerLCM(
            TwoTowerLCMConfig(
                lcm=lcm_cfg,
                diffusion=DiffusionConfig(**ckpt["diffusion_config"]),
                denoiser_layers=int(ckpt.get("denoiser_layers", 4)),
            )
        ).to(device)
    else:
        lcm = BaseLCM(lcm_cfg).to(device)

    det_cfg = DetectorConfig(**ckpt["detector_config"])
    detector = LCMDetector(lcm, det_cfg).to(device)
    detector.load_state_dict(ckpt["detector_state_dict"])
    detector.eval()
    scaler = RobustConceptScaler.from_state_dict(ckpt["scaler_state"])
    calibrator = ScoreCalibrator.from_state_dict(cal_data["calibrator"])
    threshold = float(cal_data["default_threshold"])

    by_split, _ = load_concept_sequences(Path(args.embed_dir), None)
    seqs = by_split["all"]

    results: list[dict[str, Any]] = []
    for seq in seqs:
        attr = attribute_document(
            detector,
            seq.embeddings,
            seq.concept_ids,
            seq.positions,
            scaler,
            top_k=args.topk,
            device=device,
        )
        prob = float(calibrator.predict_proba(np.array([attr["logit"]]))[0])
        verdict = "malicious" if prob >= threshold else "benign"
        top_items = attr["top_concepts"]

        sanity = attribution_sanity_check(
            detector,
            seq.embeddings,
            [int(it["index"]) for it in top_items[: min(3, len(top_items))]],
            scaler,
            seed=DEFAULT_SEED,
            device=device,
        )
        results.append(
            {
                "doc_id": seq.doc_id,
                "score": round(prob, 6),
                "threshold": threshold,
                "verdict": verdict,
                "top_k_concepts": top_items,
                "attribution_sanity_check": sanity,
            }
        )

    _emit({"scanned_documents": len(results), "results": results}, as_json=True)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "predict", quiet=False)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    device = resolve_device("auto")

    ckpt = torch.load(Path(args.lcm_ckpt), map_location=device, weights_only=False)
    lcm, scaler = build_lcm_from_checkpoint(ckpt, device)
    by_split, eot_vec = load_concept_sequences(Path(args.embed_dir), None)
    matches = [s for s in by_split["all"] if s.doc_id == args.doc]
    if not matches:
        raise ValueError(f"Document '{args.doc}' not found in {args.embed_dir}")
    seq = matches[0]

    prefix = torch.tensor(seq.embeddings, device=device, dtype=torch.float32).unsqueeze(0)
    eot_t = (
        torch.tensor(eot_vec, device=device, dtype=torch.float32) if eot_vec is not None else None
    )
    gen = lcm.generate(prefix, scaler, n_steps=args.n, eot_embedding=eot_t)

    pred_np = gen["embeddings"].detach().cpu().numpy().astype(np.float32)
    out_vec_path = Path(args.out) if args.out else Path("artifacts/predicted_z.npy")
    out_vec_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_vec_path, pred_np)

    _emit(
        {
            "doc_id": args.doc,
            "status": "PREDICTED",
            "variant": lcm.variant,
            "n_generated": gen["n_generated"],
            "stop_reason": gen["stop_reason"],
            "saved_embeddings": str(out_vec_path),
            "decoded_predictions": [],
        },
    )
    return 0


def _cmd_decode(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "decode", quiet=False)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    device = resolve_device("auto")

    ae, tokenizer, restricted = _load_ae_and_tokenizer(Path(args.ckpt), device)
    arr = np.load(Path(args.vec)).astype(np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]

    outputs: list[dict[str, Any]] = []
    for i in range(arr.shape[0]):
        z_i = torch.tensor(arr[i], device=device, dtype=torch.float32).unsqueeze(0)
        gen_ids = ae.decoder.generate(
            z_i,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            desc_id=tokenizer.desc_id,
            max_new_tokens=128,
            mode=args.mode,
        )[0]
        raw_txt = tokenizer.decode(gen_ids)
        re_ids = torch.tensor(
            [tokenizer.encode(raw_txt, max_len=ae.encoder.config.max_len)],
            device=device,
            dtype=torch.long,
        )
        re_z = ae.encode(re_ids)
        consistency = float(F.cosine_similarity(z_i, re_z, dim=-1).item())
        outputs.append(
            {
                "index": i,
                "mode": args.mode,
                "status": "OBSERVED",
                "decoded_text": restrict_decoded_text(
                    raw_txt, mode=args.mode, predicted=False, restricted=restricted
                ),
                "decoder_consistency_cosine": round(consistency, 6),
            }
        )

    _emit({"count": len(outputs), "outputs": outputs})
    return 0


def _cmd_roundtrip(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "roundtrip", quiet=False)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    device = resolve_device("auto")

    ae, tokenizer, restricted = _load_ae_and_tokenizer(Path(args.ckpt), device)
    raw_input = Path(args.text).read_text(encoding="utf-8")
    in_ids = tokenizer.encode(raw_input, max_len=ae.encoder.config.max_len)
    inp = torch.tensor([in_ids], device=device, dtype=torch.long)
    with torch.no_grad():
        z = ae.encode(inp)
        gen_ids = ae.decoder.generate(
            z,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_new_tokens=len(in_ids) + 4,
            mode="recon",
        )[0]
        decoded_raw = tokenizer.decode(gen_ids)
        re_ids = torch.tensor(
            [tokenizer.encode(decoded_raw, max_len=ae.encoder.config.max_len)],
            device=device,
            dtype=torch.long,
        )
        re_z = ae.encode(re_ids)
        cos_sim = float(F.cosine_similarity(z, re_z, dim=-1).item())

    _emit(
        {
            "input_token_len": len(in_ids),
            "decoded_token_len": len(gen_ids),
            "roundtrip_cosine": round(cos_sim, 6),
            "decoded_text": restrict_decoded_text(
                decoded_raw, mode="recon", predicted=False, restricted=restricted
            ),
        },
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    announce_phase(Phase.PROCESSING, "eval", quiet=False)
    enforce_offline_env()
    set_global_seed(DEFAULT_SEED)
    device = resolve_device("auto")
    art = Path(args.artifacts)
    suite = args.suite
    results: dict[str, Any] = {"suite": suite, "split": args.split}

    manifest_path = art / "audit" / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    doc_splits: dict[str, str] = manifest["doc_splits"]
    data_path = Path(args.data) if args.data else Path(manifest["data_path"])

    if suite in ("ae", "all") and (art / "ae" / "checkpoint_best.pt").exists():
        ae, tokenizer, _ = _load_ae_and_tokenizer(art / "ae" / "checkpoint_best.pt", device)
        recs = [r for r in load_concepts_jsonl(data_path) if doc_splits.get(r.doc_id) == args.split]
        results["ae"] = evaluate_autoencoder(
            ae,
            tokenizer,
            [r.text for r in recs],
            [r.modality for r in recs],
            max_len=ae.encoder.config.max_len,
            device=device,
            seed=DEFAULT_SEED,
        )

    if suite in ("align", "all") and (art / "teacher" / "teacher_embeddings.npy").exists():
        t_embs, t_idx = load_teacher_cache(
            art / "teacher" / "teacher_embeddings.npy",
            art / "teacher" / "teacher_index.json",
        )
        emb_dir = art / "embeddings"
        if (emb_dir / "embeddings.npy").exists():
            all_z = np.load(emb_dir / "embeddings.npy").astype(np.float32)
            with (emb_dir / "index.json").open("r", encoding="utf-8") as f:
                idx_rows = json.load(f)
            c_list: list[np.ndarray] = []
            t_list: list[np.ndarray] = []
            for row_i, row in enumerate(idx_rows):
                if doc_splits.get(row["doc_id"]) == args.split and row["concept_id"] in t_idx:
                    c_list.append(all_z[row_i])
                    t_list.append(t_embs[t_idx[row["concept_id"]]])
            if c_list:
                results["align"] = evaluate_alignment(
                    np.stack(c_list, axis=0), np.stack(t_list, axis=0), seed=DEFAULT_SEED
                )

    if suite in ("lcm", "all") and (art / "lcm_base" / "checkpoint_best.pt").exists():
        ckpt = torch.load(
            art / "lcm_base" / "checkpoint_best.pt", map_location=device, weights_only=False
        )
        lcm, scaler = build_lcm_from_checkpoint(ckpt, device)
        by_split, _ = load_concept_sequences(art / "embeddings", manifest_path)
        results["lcm"] = evaluate_lcm_next_concept(
            lcm, scaler, by_split[args.split], device=device, seed=DEFAULT_SEED
        )

    if suite in ("downstream", "all") and (art / "detect" / "checkpoint_best.pt").exists():
        det_dir = art / "detect"
        ckpt = torch.load(det_dir / "checkpoint_best.pt", map_location=device, weights_only=False)
        with (det_dir / "calibration.json").open("r", encoding="utf-8") as f:
            cal_data = json.load(f)
        from codelcm.lcm.base_lcm import BaseLCM, LCMConfig
        from codelcm.lcm.two_tower_lcm import DiffusionConfig, TwoTowerLCM, TwoTowerLCMConfig

        lcm_cfg = LCMConfig.from_dict(ckpt["lcm_config"])
        lcm_b: BaseLCM | TwoTowerLCM
        if ckpt.get("variant") == "two_tower":
            lcm_b = TwoTowerLCM(
                TwoTowerLCMConfig(
                    lcm=lcm_cfg,
                    diffusion=DiffusionConfig(**ckpt["diffusion_config"]),
                    denoiser_layers=int(ckpt.get("denoiser_layers", 4)),
                )
            ).to(device)
        else:
            lcm_b = BaseLCM(lcm_cfg).to(device)
        detector = LCMDetector(lcm_b, DetectorConfig(**ckpt["detector_config"])).to(device)
        detector.load_state_dict(ckpt["detector_state_dict"])
        scaler = RobustConceptScaler.from_state_dict(ckpt["scaler_state"])
        calibrator = ScoreCalibrator.from_state_dict(cal_data["calibrator"])
        by_split, _ = load_concept_sequences(art / "embeddings", manifest_path)
        results["downstream"] = evaluate_detection_suite(
            detector,
            scaler,
            calibrator,
            by_split["train"],
            by_split[args.split],
            val_thresholds=cal_data["thresholds"],
            seed=DEFAULT_SEED,
            device=device,
        )

    _emit(results)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lcm",
        description="Code-Concept Large Concept Model (Encoder, Decoder, LCM) CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser(
        "env-check", help="Check GPU, VRAM (GB), disk (GB), torch, sonar-space, libs."
    )
    p_env.set_defaults(func=_cmd_env_check)

    p_info = sub.add_parser("info", help="Print model sizes (MB/GB), device, and versions.")
    p_info.set_defaults(func=_cmd_info)

    p_audit = sub.add_parser(
        "audit", help="Validate concepts.jsonl, create splits, report token lengths."
    )
    p_audit.add_argument("data", help="Path to concepts.jsonl")
    p_audit.add_argument("out", help="Output directory for manifest & audit report")
    p_audit.set_defaults(func=_cmd_audit)

    p_tok = sub.add_parser(
        "tokenizer", help="Train BPE tokenizer on train split and write tokens.parquet."
    )
    p_tok.add_argument("data", help="Path to concepts.jsonl")
    p_tok.add_argument("out", help="Output file or directory")
    p_tok.add_argument("manifest", nargs="?", default=None, help="Path to audit manifest.json")
    p_tok.add_argument("vocab_size", nargs="?", type=int, default=32000, help="Target vocabulary size")
    p_tok.set_defaults(func=_cmd_tokenizer)

    p_align = sub.add_parser(
        "train-align", help="Milestone A: encoder-only teacher-student alignment."
    )
    p_align.add_argument("config", help="Path to align.yaml")
    p_align.set_defaults(func=_cmd_train_align)

    p_ae = sub.add_parser("train-ae", help="Train SONAR-style ConceptAutoencoder.")
    p_ae.add_argument("config", help="Path to ae.yaml")
    p_ae.set_defaults(func=_cmd_train_ae)

    p_emb = sub.add_parser("embed", help="Encode concepts.jsonl to embeddings.npy and index.json.")
    p_emb.add_argument("data", help="Path to concepts.jsonl or folder containing it")
    p_emb.add_argument("ckpt", help="Path to encoder/AE checkpoint")
    p_emb.add_argument("out", help="Output directory for embeddings")
    p_emb.add_argument("tokenizer", nargs="?", default=None, help="Optional tokenizer.json path")
    p_emb.set_defaults(func=_cmd_embed)

    p_lcm = sub.add_parser("train-lcm", help="Self-supervised next-concept LCM pretraining.")
    p_lcm.add_argument("config", help="Path to lcm.yaml")
    p_lcm.add_argument(
        "variant", nargs="?", choices=["base", "two_tower"], default=None, help="Override variant"
    )
    p_lcm.set_defaults(func=_cmd_train_lcm)

    p_det = sub.add_parser("train-detect", help="Train detection head on pretrained LCM.")
    p_det.add_argument("config", help="Path to detect.yaml")
    p_det.set_defaults(func=_cmd_train_detect)

    p_scan = sub.add_parser(
        "scan", help="Score documents and report verdict + top-K attributed concepts."
    )
    p_scan.add_argument("detect_dir", help="Detector artifact directory")
    p_scan.add_argument("embed_dir", help="Embeddings directory")
    p_scan.add_argument(
        "topk", nargs="?", type=int, default=1, help="Number of attributed concepts to report"
    )
    p_scan.set_defaults(func=_cmd_scan)

    p_pred = sub.add_parser("predict", help="Predict next concept embeddings (flagged PREDICTED).")
    p_pred.add_argument("doc", help="Document ID prefix")
    p_pred.add_argument(
        "lcm_ckpt", nargs="?", default="artifacts/lcm_base/checkpoint_best.pt", help="LCM checkpoint"
    )
    p_pred.add_argument(
        "embed_dir", nargs="?", default="artifacts/embeddings", help="Embeddings directory"
    )
    p_pred.add_argument("n", nargs="?", type=int, default=3, help="Number of next concepts to predict")
    p_pred.add_argument("out", nargs="?", default=None, help="Output .npy path for predicted embeddings")
    p_pred.set_defaults(func=_cmd_predict)

    p_dec = sub.add_parser(
        "decode", help="Decode saved concept vector(s) (.npy) with restricted decoder."
    )
    p_dec.add_argument("vec", help="Path to .npy vector(s)")
    p_dec.add_argument(
        "ckpt", nargs="?", default="artifacts/ae/checkpoint_best.pt", help="Autoencoder checkpoint"
    )
    p_dec.add_argument(
        "mode", nargs="?", choices=["recon", "describe"], default="recon", help="Decoder mode"
    )
    p_dec.set_defaults(func=_cmd_decode)

    p_rt = sub.add_parser(
        "roundtrip", help="Encode -> decode text file and report cosine similarity."
    )
    p_rt.add_argument("text", help="Path to inert text file")
    p_rt.add_argument(
        "ckpt", nargs="?", default="artifacts/ae/checkpoint_best.pt", help="Autoencoder checkpoint"
    )
    p_rt.set_defaults(func=_cmd_roundtrip)

    p_eval = sub.add_parser("eval", help="Run evaluation suites with 95% bootstrap CIs.")
    p_eval.add_argument("suite", choices=["ae", "align", "lcm", "downstream", "all"])
    p_eval.add_argument("split", nargs="?", choices=["train", "val", "test"], default="test")
    p_eval.add_argument("artifacts", nargs="?", default="artifacts", help="Root artifacts directory")
    p_eval.add_argument("data", nargs="?", default=None, help="Optional concepts.jsonl path override")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except MissingDataError as exc:
        print(f"ERROR (missing data): {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
