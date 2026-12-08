from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from codelcm.data.audit import _parse_timestamp
from codelcm.lcm.base_lcm import BaseLCM
from codelcm.lcm.detector import LCMDetector, ScoreCalibrator
from codelcm.lcm.sequence import ConceptSequence, RobustConceptScaler
from codelcm.lcm.two_tower_lcm import TwoTowerLCM
from codelcm.models.autoencoder import ConceptAutoencoder
from codelcm.tokenizer.bpe import CodeTokenizer


def bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = lambda x: float(np.mean(x)),
    *,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    point = float(stat_fn(arr))
    if arr.size == 1:
        return {"mean": round(point, 6), "ci_low": round(point, 6), "ci_high": round(point, 6)}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = arr[rng.integers(0, arr.size, size=arr.size)]
        boots[i] = float(stat_fn(sample))
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return {"mean": round(point, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)}


def bootstrap_paired_metric(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 300,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return {"value": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    point = float(metric_fn(y_true, y_score))
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    n = y_true.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        boots.append(float(metric_fn(yt, y_score[idx])))
    if not boots:
        return {"value": round(point, 6), "ci_low": round(point, 6), "ci_high": round(point, 6)}
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return {"value": round(point, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6)}


def normalized_edit_distance(ref: list[int], hyp: list[int]) -> float:
    n, m = len(ref), len(hyp)
    if n == 0 and m == 0:
        return 0.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return float(dp[m]) / float(max(n, m, 1))


def sentence_bleu(ref: list[str], hyp: list[str], max_n: int = 4) -> float:
    if not ref or not hyp:
        return 0.0
    precisions: list[float] = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(tuple(ref[i : i + n]) for i in range(max(0, len(ref) - n + 1)))
        hyp_ngrams = Counter(tuple(hyp[i : i + n]) for i in range(max(0, len(hyp) - n + 1)))
        clipped = sum(min(count, ref_ngrams[ng]) for ng, count in hyp_ngrams.items())
        total = max(1, sum(hyp_ngrams.values()))
        precisions.append((clipped + 1.0) / (total + 1.0))
    bp = 1.0 if len(hyp) >= len(ref) else math.exp(1.0 - float(len(ref)) / float(max(1, len(hyp))))
    log_avg = sum(math.log(p) for p in precisions) / float(max_n)
    return float(bp * math.exp(log_avg))


@torch.no_grad()
def evaluate_autoencoder(
    model: ConceptAutoencoder,
    tokenizer: CodeTokenizer,
    texts: list[str],
    modalities: list[str | None],
    *,
    max_len: int = 128,
    noise_scales: list[float] | None = None,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    dev = device or next(model.parameters()).device
    model.eval()

    tok_accs: list[float] = []
    edit_dists: list[float] = []
    bleus: list[float] = []
    stratified: dict[str, list[float]] = {"0-32": [], "33-64": [], "65-128": [], "129+": []}

    encoded_z: list[torch.Tensor] = []
    ref_id_lists: list[list[int]] = []

    for text, mod in zip(texts, modalities, strict=True):
        ids = tokenizer.encode(text, modality=mod, max_len=max_len)
        ref_id_lists.append(ids)
        inp = torch.tensor([ids], device=dev, dtype=torch.long)
        z = model.encode(inp)
        encoded_z.append(z)

        if len(ids) > 1:
            logits = model.decode(z, inp[:, :-1], mode="recon")
            preds = logits.argmax(dim=-1)[0].tolist()
            tgt = ids[1:]
            acc = sum(1 for p, t in zip(preds, tgt, strict=True) if p == t) / float(len(tgt))
            tok_accs.append(acc)

        gen_ids = model.decoder.generate(
            z,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_new_tokens=len(ids) + 4,
            mode="recon",
        )[0]
        edit_dists.append(normalized_edit_distance(ids, gen_ids))
        ref_words = tokenizer.decode(ids).split()
        hyp_words = tokenizer.decode(gen_ids).split()
        b_score = sentence_bleu(ref_words, hyp_words)
        bleus.append(b_score)

        tlen = len(ids)
        if tlen <= 32:
            stratified["0-32"].append(b_score)
        elif tlen <= 64:
            stratified["33-64"].append(b_score)
        elif tlen <= 128:
            stratified["65-128"].append(b_score)
        else:
            stratified["129+"].append(b_score)

    scales = noise_scales or [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
    rng = torch.Generator(device=dev)
    rng.manual_seed(seed)
    fragility: dict[str, float] = {}
    sample_n = min(len(encoded_z), 32)
    for sigma in scales:
        accs_s: list[float] = []
        for i in range(sample_n):
            ids = ref_id_lists[i]
            if len(ids) <= 1:
                continue
            inp = torch.tensor([ids], device=dev, dtype=torch.long)
            z_noisy = encoded_z[i] + sigma * torch.randn(
                encoded_z[i].shape, generator=rng, device=dev, dtype=encoded_z[i].dtype
            )
            logits = model.decode(z_noisy, inp[:, :-1], mode="recon")
            preds = logits.argmax(dim=-1)[0].tolist()
            tgt = ids[1:]
            accs_s.append(
                sum(1 for p, t in zip(preds, tgt, strict=True) if p == t) / float(len(tgt))
            )
        fragility[f"sigma_{sigma:g}"] = round(float(np.mean(accs_s)) if accs_s else 0.0, 6)

    return {
        "token_accuracy": bootstrap_ci(np.array(tok_accs), seed=seed),
        "normalized_edit_distance": bootstrap_ci(np.array(edit_dists), seed=seed),
        "bleu": bootstrap_ci(np.array(bleus), seed=seed),
        "roundtrip_autobleu_by_length": {
            bucket: round(float(np.mean(vals)), 6) if vals else None
            for bucket, vals in stratified.items()
        },
        "bottleneck_fragility_token_acc": fragility,
    }


def evaluate_alignment(
    code_embeddings: np.ndarray,
    teacher_embeddings: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    if code_embeddings.shape[0] == 0:
        return {
            "recall_at_1": 0.0,
            "recall_at_10": 0.0,
            "mean_cosine": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        }

    c_norm = code_embeddings / np.linalg.norm(code_embeddings, axis=1, keepdims=True).clip(min=1e-8)
    t_norm = teacher_embeddings / np.linalg.norm(teacher_embeddings, axis=1, keepdims=True).clip(
        min=1e-8
    )
    sim_matrix = c_norm @ t_norm.T
    diag_cos = np.diag(sim_matrix)

    n = sim_matrix.shape[0]
    ranks = np.argsort(-sim_matrix, axis=1)
    r1 = float(np.mean([1.0 if ranks[i, 0] == i else 0.0 for i in range(n)]))
    k10 = min(10, n)
    r10 = float(np.mean([1.0 if i in ranks[i, :k10] else 0.0 for i in range(n)]))

    return {
        "n_pairs": int(n),
        "recall_at_1": round(r1, 6),
        "recall_at_10": round(r10, 6),
        "mean_cosine": bootstrap_ci(diag_cos, seed=seed),
    }


@torch.no_grad()
def evaluate_lcm_next_concept(
    lcm: BaseLCM | TwoTowerLCM,
    scaler: RobustConceptScaler,
    sequences: list[ConceptSequence],
    *,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    dev = device or next(lcm.parameters()).device
    lcm.eval()

    lcm_mses: list[float] = []
    lcm_cos: list[float] = []
    copy_mses: list[float] = []
    copy_cos: list[float] = []
    mean_mses: list[float] = []
    mean_cos: list[float] = []
    diversity_cos: list[float] = []

    for seq in sequences:
        if seq.length < 2:
            continue
        emb = seq.embeddings[: lcm.config.max_concepts]
        prefix = torch.tensor(emb[:-1], device=dev, dtype=torch.float32).unsqueeze(0)
        target = torch.tensor(emb[-1], device=dev, dtype=torch.float32).unsqueeze(0)

        if isinstance(lcm, TwoTowerLCM):
            pred = lcm.sample_next(prefix, scaler, seed=seed)
            pred2 = lcm.sample_next(prefix, scaler, seed=seed + 101)
            div = 1.0 - float(F.cosine_similarity(pred, pred2, dim=-1).item())
            diversity_cos.append(div)
        else:
            pred = lcm.predict_next(prefix, scaler)

        copy_pred = prefix[:, -1, :]
        mean_pred = prefix.mean(dim=1)

        lcm_mses.append(float(F.mse_loss(pred, target).item()))
        lcm_cos.append(float(F.cosine_similarity(pred, target, dim=-1).item()))
        copy_mses.append(float(F.mse_loss(copy_pred, target).item()))
        copy_cos.append(float(F.cosine_similarity(copy_pred, target, dim=-1).item()))
        mean_mses.append(float(F.mse_loss(mean_pred, target).item()))
        mean_cos.append(float(F.cosine_similarity(mean_pred, target, dim=-1).item()))

    res: dict[str, Any] = {
        "n_sequences": len(lcm_mses),
        "lcm_mse": bootstrap_ci(np.array(lcm_mses), seed=seed),
        "lcm_cosine": bootstrap_ci(np.array(lcm_cos), seed=seed),
        "baseline_copy_previous": {
            "mse": bootstrap_ci(np.array(copy_mses), seed=seed),
            "cosine": bootstrap_ci(np.array(copy_cos), seed=seed),
        },
        "baseline_mean_of_context": {
            "mse": bootstrap_ci(np.array(mean_mses), seed=seed),
            "cosine": bootstrap_ci(np.array(mean_cos), seed=seed),
        },
    }
    if diversity_cos:
        res["diffusion_sample_diversity_1_minus_cos"] = bootstrap_ci(
            np.array(diversity_cos), seed=seed
        )
    return res


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    benign = y_score[y_true == 0]
    mal = y_score[y_true == 1]
    if benign.size == 0 or mal.size == 0:
        return 0.0
    thr = float(np.quantile(benign, max(0.0, min(1.0, 1.0 - target_fpr))))
    return float(np.mean(mal >= thr))


def compute_ece_and_reliability(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    table: list[dict[str, float | int]] = []
    n = max(1, y_true.size)
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        avg_conf = float(y_prob[mask].mean())
        avg_acc = float(y_true[mask].mean())
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        table.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_confidence": round(avg_conf, 4),
                "empirical_positive_rate": round(avg_acc, 4),
            }
        )
    return {"ece": round(float(ece), 6), "reliability_table": table}


def precision_at_base_rate(tpr: float, fpr: float, base_rate: float) -> float:
    num = tpr * base_rate
    den = num + fpr * (1.0 - base_rate)
    return float(num / den) if den > 0.0 else 0.0


@torch.no_grad()
def score_detector_sequences(
    detector: LCMDetector,
    scaler: RobustConceptScaler,
    calibrator: ScoreCalibrator,
    sequences: list[ConceptSequence],
    *,
    shuffle_order: bool = False,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    dev = device or next(detector.parameters()).device
    detector.eval()
    rng = np.random.default_rng(seed)

    logits: list[float] = []
    labels: list[int] = []
    for seq in sequences:
        if seq.label is None:
            continue
        emb = seq.embeddings[: detector.lcm.config.max_concepts].copy()
        if shuffle_order and emb.shape[0] > 1:
            emb = emb[rng.permutation(emb.shape[0])]
        z_t = torch.tensor(emb, device=dev, dtype=torch.float32).unsqueeze(0)
        z_norm = scaler.transform_torch(z_t)
        logit = float(detector(z_norm)["logits"][0].item())
        logits.append(logit)
        labels.append(int(seq.label))

    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    probs = (
        calibrator.predict_proba(logits_arr)
        if logits_arr.size > 0
        else np.array([], dtype=np.float64)
    )
    return labels_arr, probs


def evaluate_detection_suite(
    detector: LCMDetector,
    scaler: RobustConceptScaler,
    calibrator: ScoreCalibrator,
    train_seqs: list[ConceptSequence],
    test_seqs: list[ConceptSequence],
    *,
    val_thresholds: dict[str, float],
    realistic_base_rate: float = 0.01,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    y_test, lcm_probs = score_detector_sequences(
        detector, scaler, calibrator, test_seqs, shuffle_order=False, seed=seed, device=device
    )
    _, shuffled_probs = score_detector_sequences(
        detector, scaler, calibrator, test_seqs, shuffle_order=True, seed=seed + 7, device=device
    )

    lcm_roc = bootstrap_paired_metric(
        y_test, lcm_probs, lambda yt, ys: float(roc_auc_score(yt, ys)), seed=seed
    )
    lcm_pr = bootstrap_paired_metric(
        y_test, lcm_probs, lambda yt, ys: float(average_precision_score(yt, ys)), seed=seed
    )
    tpr_01 = bootstrap_paired_metric(
        y_test, lcm_probs, lambda yt, ys: tpr_at_fpr(yt, ys, 0.001), seed=seed
    )
    tpr_1 = bootstrap_paired_metric(
        y_test, lcm_probs, lambda yt, ys: tpr_at_fpr(yt, ys, 0.01), seed=seed
    )

    op_points: dict[str, Any] = {}
    for name, thr in val_thresholds.items():
        preds = (lcm_probs >= thr).astype(np.int64)
        tp = int(((preds == 1) & (y_test == 1)).sum())
        fp = int(((preds == 1) & (y_test == 0)).sum())
        fn = int(((preds == 0) & (y_test == 1)).sum())
        tn = int(((preds == 0) & (y_test == 0)).sum())
        tpr_v = tp / max(1, tp + fn)
        fpr_v = fp / max(1, fp + tn)
        bal_prec = tp / max(1, tp + fp)
        real_prec = precision_at_base_rate(tpr_v, fpr_v, realistic_base_rate)
        op_points[name] = {
            "threshold": thr,
            "observed_tpr": round(tpr_v, 6),
            "observed_fpr": round(fpr_v, 6),
            "balanced_precision": round(bal_prec, 6),
            f"precision_at_{realistic_base_rate * 100:g}pct_base_rate": round(real_prec, 6),
        }

    labeled_train = [s for s in train_seqs if s.label is not None]
    labeled_test = [s for s in test_seqs if s.label is not None]
    x_tr_mean = np.stack([s.embeddings.mean(axis=0) for s in labeled_train], axis=0)
    y_tr = np.array([int(s.label or 0) for s in labeled_train], dtype=np.int64)
    x_te_mean = np.stack([s.embeddings.mean(axis=0) for s in labeled_test], axis=0)

    baseline_a: dict[str, Any] = {}
    if len(np.unique(y_tr)) >= 2 and len(np.unique(y_test)) >= 2:
        lr_clf = LogisticRegression(max_iter=500, random_state=seed)
        lr_clf.fit(x_tr_mean, y_tr)
        lr_probs = lr_clf.predict_proba(x_te_mean)[:, 1]
        baseline_a["logreg_mean_pool_roc_auc"] = round(float(roc_auc_score(y_test, lr_probs)), 6)

        gbdt = GradientBoostingClassifier(n_estimators=50, max_depth=3, random_state=seed)
        gbdt.fit(x_tr_mean, y_tr)
        gbdt_probs = gbdt.predict_proba(x_te_mean)[:, 1]
        baseline_a["gbdt_mean_pool_roc_auc"] = round(float(roc_auc_score(y_test, gbdt_probs)), 6)
    else:
        baseline_a["note"] = "Insufficient class diversity for mean-pooled baselines."

    shuf_roc = bootstrap_paired_metric(
        y_test, shuffled_probs, lambda yt, ys: float(roc_auc_score(yt, ys)), seed=seed
    )

    baseline_c: dict[str, Any] = {"available": False, "suspect_shortcut": False}
    has_meta = any(bool(s.meta) for s in labeled_train) and any(bool(s.meta) for s in labeled_test)
    if has_meta and len(np.unique(y_tr)) >= 2 and len(np.unique(y_test)) >= 2:
        vec = DictVectorizer(sparse=False)
        x_tr_meta = vec.fit_transform([s.meta for s in labeled_train])
        x_te_meta = vec.transform([s.meta for s in labeled_test])
        if x_tr_meta.shape[1] > 0:
            meta_clf = LogisticRegression(max_iter=500, random_state=seed)
            meta_clf.fit(x_tr_meta, y_tr)
            meta_probs = meta_clf.predict_proba(x_te_meta)[:, 1]
            meta_auc = float(roc_auc_score(y_test, meta_probs))
            suspect = meta_auc >= (lcm_roc["value"] - 0.03)
            baseline_c = {
                "available": True,
                "meta_only_roc_auc": round(meta_auc, 6),
                "suspect_shortcut": bool(suspect),
                "warning": (
                    "SUSPECT RESULT: Metadata-only classifier is close to or exceeds LCM ROC-AUC."
                    if suspect
                    else None
                ),
            }

    best_base_a = max(
        float(baseline_a.get("logreg_mean_pool_roc_auc", 0.0)),
        float(baseline_a.get("gbdt_mean_pool_roc_auc", 0.0)),
    )
    lcm_beats_mean_pool = bool(lcm_roc["value"] > best_base_a)

    drift_by_bucket: list[dict[str, Any]] = []
    ts_pairs: list[tuple[float, int, float]] = []
    for seq, prob in zip(labeled_test, lcm_probs, strict=True):
        ts = _parse_timestamp(seq.timestamp)
        if ts is not None and seq.label is not None:
            ts_pairs.append((ts, int(seq.label), float(prob)))
    if len(ts_pairs) >= 6:
        ts_pairs.sort(key=lambda x: x[0])
        n_buckets = min(4, max(2, len(ts_pairs) // 4))
        chunks = np.array_split(np.arange(len(ts_pairs)), n_buckets)
        for b_idx, idxs in enumerate(chunks):
            yt_b = np.array([ts_pairs[int(i)][1] for i in idxs], dtype=np.int64)
            yp_b = np.array([ts_pairs[int(i)][2] for i in idxs], dtype=np.float64)
            auc_b = float(roc_auc_score(yt_b, yp_b)) if len(np.unique(yt_b)) >= 2 else None
            drift_by_bucket.append(
                {
                    "bucket": b_idx,
                    "count": int(len(idxs)),
                    "roc_auc": round(auc_b, 6) if auc_b is not None else None,
                }
            )

    return {
        "n_test_docs": int(y_test.size),
        "lcm_roc_auc": lcm_roc,
        "lcm_pr_auc": lcm_pr,
        "tpr_at_0.1pct_fpr": tpr_01,
        "tpr_at_1pct_fpr": tpr_1,
        "calibration": compute_ece_and_reliability(y_test, lcm_probs),
        "operating_points": op_points,
        "baseline_a_mean_pool": baseline_a,
        "lcm_beats_mean_pool_baseline": lcm_beats_mean_pool,
        "baseline_b_shuffled_order_roc_auc": shuf_roc,
        "baseline_c_metadata_shortcut": baseline_c,
        "drift_by_time_bucket": drift_by_bucket,
    }
