from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from codelcm.models.decoder import ConceptDecoder, DecoderConfig
from codelcm.models.encoder import ConceptEncoder, EncoderConfig


@dataclass
class AutoencoderLossWeights:
    ce_recon: float = 1.0
    dae: float = 1.0
    mse_align: float = 0.0
    desc: float = 0.0


def corrupt_token_sequence(
    token_ids: list[int],
    *,
    mask_id: int,
    special_ids: set[int],
    mask_prob: float = 0.20,
    span_delete_prob: float = 0.10,
    shuffle_prob: float = 0.15,
    rng: random.Random | None = None,
) -> list[int]:
    r = rng if rng is not None else random.Random()
    if len(token_ids) <= 3:
        return list(token_ids)

    prefix: list[int] = []
    idx = 0
    while idx < len(token_ids) and token_ids[idx] in special_ids:
        prefix.append(token_ids[idx])
        idx += 1
    suffix: list[int] = []
    end = len(token_ids)
    while end > idx and token_ids[end - 1] in special_ids:
        suffix.append(token_ids[end - 1])
        end -= 1
    suffix.reverse()
    body = list(token_ids[idx:end])
    if not body:
        return list(token_ids)

    if len(body) >= 6 and r.random() < shuffle_prob:
        n_chunks = min(4, max(2, len(body) // 4))
        chunk_size = max(1, len(body) // n_chunks)
        chunks = [body[i : i + chunk_size] for i in range(0, len(body), chunk_size)]
        r.shuffle(chunks)
        body = [t for ch in chunks for t in ch]

    if len(body) >= 4 and r.random() < span_delete_prob:
        span_len = max(1, min(len(body) // 4, r.randint(1, 4)))
        start = r.randint(0, len(body) - span_len)
        body = body[:start] + body[start + span_len :]

    corrupted_body: list[int] = []
    for tok in body:
        if r.random() < mask_prob:
            corrupted_body.append(mask_id)
        else:
            corrupted_body.append(tok)

    return prefix + corrupted_body + suffix


class ConceptAutoencoder(nn.Module):
    def __init__(self, enc_config: EncoderConfig, dec_config: DecoderConfig) -> None:
        super().__init__()
        if enc_config.bottleneck_dim != dec_config.bottleneck_dim:
            raise ValueError(
                f"Encoder bottleneck_dim ({enc_config.bottleneck_dim}) != "
                f"Decoder bottleneck_dim ({dec_config.bottleneck_dim})"
            )
        self.encoder = ConceptEncoder(enc_config)
        self.decoder = ConceptDecoder(dec_config)
        self.pad_id = enc_config.pad_id

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return cast(torch.Tensor, self.encoder(input_ids, attention_mask=attention_mask))

    def decode(
        self,
        z: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        mode: str = "recon",
    ) -> torch.Tensor:
        return cast(torch.Tensor, self.decoder(z, target_ids, mode=mode))

    def compute_losses(
        self,
        *,
        clean_ids: torch.Tensor,
        noisy_ids: torch.Tensor | None,
        weights: AutoencoderLossWeights,
        teacher_z: torch.Tensor | None = None,
        teacher_mask: torch.Tensor | None = None,
        desc_ids: torch.Tensor | None = None,
        desc_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_clean = self.encode(clean_ids)
        total = torch.zeros((), device=clean_ids.device, dtype=z_clean.dtype)
        losses: dict[str, torch.Tensor] = {}

        if weights.ce_recon > 0.0:
            dec_in = clean_ids[:, :-1]
            dec_tgt = clean_ids[:, 1:]
            logits = self.decode(z_clean, dec_in, mode="recon")
            ce_recon = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                dec_tgt.reshape(-1),
                ignore_index=self.pad_id,
            )
            losses["ce_recon"] = ce_recon
            total = total + weights.ce_recon * ce_recon

        if weights.dae > 0.0 and noisy_ids is not None:
            z_noisy = self.encode(noisy_ids)
            dec_in = clean_ids[:, :-1]
            dec_tgt = clean_ids[:, 1:]
            logits_dae = self.decode(z_noisy, dec_in, mode="recon")
            ce_dae = F.cross_entropy(
                logits_dae.reshape(-1, logits_dae.size(-1)),
                dec_tgt.reshape(-1),
                ignore_index=self.pad_id,
            )
            losses["dae"] = ce_dae
            total = total + weights.dae * ce_dae

        if weights.mse_align > 0.0 and teacher_z is not None:
            if teacher_mask is not None and bool(teacher_mask.any()):
                mse_align = F.mse_loss(z_clean[teacher_mask], teacher_z[teacher_mask])
                losses["mse_align"] = mse_align
                total = total + weights.mse_align * mse_align
            elif teacher_mask is None:
                mse_align = F.mse_loss(z_clean, teacher_z)
                losses["mse_align"] = mse_align
                total = total + weights.mse_align * mse_align

        if weights.desc > 0.0 and desc_ids is not None:
            if desc_mask is not None and bool(desc_mask.any()):
                sub_z = z_clean[desc_mask]
                sub_desc = desc_ids[desc_mask]
                logits_desc = self.decode(sub_z, sub_desc[:, :-1], mode="describe")
                ce_desc = F.cross_entropy(
                    logits_desc.reshape(-1, logits_desc.size(-1)),
                    sub_desc[:, 1:].reshape(-1),
                    ignore_index=self.pad_id,
                )
                losses["desc"] = ce_desc
                total = total + weights.desc * ce_desc

        losses["total"] = total
        return losses
