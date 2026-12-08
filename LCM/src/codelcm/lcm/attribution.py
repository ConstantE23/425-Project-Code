from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from codelcm.lcm.detector import LCMDetector
from codelcm.lcm.sequence import RobustConceptScaler


def compute_attention_rollout(
    lcm_attns: list[torch.Tensor],
    pool_weights: torch.Tensor,
) -> np.ndarray:
    seq_len = int(pool_weights.shape[1])
    device = pool_weights.device
    rollout = torch.eye(seq_len, device=device, dtype=torch.float32)

    for attn in lcm_attns:
        a_mean = attn[0].float().mean(dim=0)
        a_res = 0.5 * a_mean + 0.5 * torch.eye(seq_len, device=device, dtype=torch.float32)
        a_res = a_res / a_res.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        rollout = torch.matmul(a_res, rollout)

    pw = pool_weights[0].float()
    contrib = torch.matmul(pw.unsqueeze(0), rollout).squeeze(0)
    contrib = contrib / contrib.sum().clamp(min=1e-8)
    return contrib.detach().cpu().numpy().astype(np.float64)


def attribute_document(
    detector: LCMDetector,
    embeddings_raw: np.ndarray,
    concept_ids: list[str],
    positions: list[int],
    scaler: RobustConceptScaler,
    *,
    top_k: int = 10,
    device: torch.device | None = None,
) -> dict[str, Any]:
    dev = device or next(detector.parameters()).device
    detector.eval()

    max_c = detector.lcm.config.max_concepts
    emb_slice = embeddings_raw[:max_c]
    cids = concept_ids[:max_c]
    pos_slice = positions[:max_c]

    z_raw = torch.tensor(emb_slice, device=dev, dtype=torch.float32).unsqueeze(0)
    z_norm = scaler.transform_torch(z_raw).detach().requires_grad_(True)

    out = detector(z_norm, return_attn_weights=True)
    logit: torch.Tensor = out["logits"][0]
    detector.zero_grad(set_to_none=True)
    logit.backward()

    assert z_norm.grad is not None
    grad_x_in = (
        (z_norm.grad[0] * z_norm[0]).abs().sum(dim=-1).detach().cpu().numpy().astype(np.float64)
    )
    if grad_x_in.sum() > 0:
        grad_x_in = grad_x_in / grad_x_in.sum()

    rollout = compute_attention_rollout(out["lcm_attns"], out["pool_weights"])
    combined = 0.5 * grad_x_in + 0.5 * rollout

    order = np.argsort(-combined)
    k = min(top_k, len(cids))
    top_concepts: list[dict[str, Any]] = []
    for idx in order[:k]:
        i = int(idx)
        top_concepts.append(
            {
                "index": i,
                "concept_id": cids[i],
                "position": pos_slice[i],
                "contribution": round(float(combined[i]), 6),
                "grad_x_input": round(float(grad_x_in[i]), 6),
                "attention_rollout": round(float(rollout[i]), 6),
            }
        )

    return {
        "logit": float(logit.detach().cpu().item()),
        "top_concepts": top_concepts,
        "all_contributions": combined.tolist(),
    }


@torch.no_grad()
def attribution_sanity_check(
    detector: LCMDetector,
    embeddings_raw: np.ndarray,
    top_k_indices: list[int],
    scaler: RobustConceptScaler,
    *,
    n_random_trials: int = 5,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    dev = device or next(detector.parameters()).device
    detector.eval()
    max_c = detector.lcm.config.max_concepts
    emb = embeddings_raw[:max_c]
    n = emb.shape[0]
    k = min(len(top_k_indices), max(0, n - 1))
    if k == 0 or n <= 1:
        return {
            "passed": True,
            "base_prob": 0.0,
            "drop_topk": 0.0,
            "mean_drop_random": 0.0,
            "note": "Document too short for deletion sanity check.",
        }

    def _score(arr: np.ndarray) -> float:
        t = torch.tensor(arr, device=dev, dtype=torch.float32).unsqueeze(0)
        z_norm = scaler.transform_torch(t)
        logit = float(detector(z_norm)["logits"][0].item())
        return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))

    base_prob = _score(emb)

    keep_topk = [i for i in range(n) if i not in set(top_k_indices[:k])]
    prob_no_topk = _score(emb[keep_topk])
    drop_topk = base_prob - prob_no_topk

    rng = random.Random(seed)
    random_drops: list[float] = []
    all_indices = list(range(n))
    for _ in range(n_random_trials):
        rand_del = set(rng.sample(all_indices, k))
        keep_rand = [i for i in range(n) if i not in rand_del]
        random_drops.append(base_prob - _score(emb[keep_rand]))

    mean_drop_random = float(np.mean(random_drops))
    return {
        "passed": bool(drop_topk >= mean_drop_random),
        "base_prob": round(base_prob, 6),
        "prob_without_topk": round(prob_no_topk, 6),
        "drop_topk": round(drop_topk, 6),
        "mean_drop_random": round(mean_drop_random, 6),
    }
