"""Shared dataset, scalers, multi-task architectures (A1, A2, A3), and losses for Task A."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

GOP_SCALE_DIM = 10  # First 10 GOP cols are continuous; cols 10, 11 are phone_id & stress_flag


def compute_gop_scaler(records: list[dict]) -> dict[str, torch.Tensor]:
    chunks = [r["gop_features"][:, :GOP_SCALE_DIM].float() for r in records if len(r["gop_features"]) > 0]
    cat = torch.cat(chunks, dim=0)
    return {
        "mean": cat.mean(dim=0),
        "std": cat.std(dim=0, unbiased=False).clamp(min=1e-6),
    }


class TaskACachedDataset(Dataset):
    def __init__(self, records: list[dict], gop_scaler: dict[str, torch.Tensor], clip_val: float = 10.0):
        self.records = records
        self.mean = gop_scaler["mean"].float()
        self.std = gop_scaler["std"].float()
        self.clip_val = clip_val

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        gop = r["gop_features"].float().clone()
        gop[:, :GOP_SCALE_DIM] = ((gop[:, :GOP_SCALE_DIM] - self.mean) / self.std).clamp(
            -self.clip_val, self.clip_val
        )
        w_targets = r["word_targets"]
        w_acc = torch.tensor([float(w["accuracy_norm"]) for w in w_targets], dtype=torch.float32)
        w_stress_lbl = torch.tensor([1.0 if int(w["stress"]) == 10 else 0.0 for w in w_targets], dtype=torch.float32)

        # Mask stress loss strictly to polysyllabic words (>=2 stress-marked vowels) with valid {5, 10}
        w_indices = r["word_indices"].long()
        stress_flags = r["gop_features"][:, 11]
        w_stress_mask = []
        for wi, w in enumerate(w_targets):
            vowel_cnt = int(((w_indices == wi) & (stress_flags >= 0.0)).sum().item())
            w_stress_mask.append(vowel_cnt >= 2 and int(w["stress"]) in (5, 10))

        st = r["sentence_targets"]
        return {
            "utterance_id": r["utterance_id"],
            "gop_features": gop,
            "phone_embeddings": r["phone_embeddings"],
            "word_indices": w_indices,
            "canonical_phone_ids": r["canonical_phone_ids"].long(),
            "phone_targets_raw": r["phone_targets_raw"].float(),
            "phone_targets_norm": r["phone_targets_norm"].float(),
            "word_acc_norm": w_acc,
            "word_stress_lbl": w_stress_lbl,
            "word_stress_mask": torch.tensor(w_stress_mask, dtype=torch.bool),
            "sent_targets_norm": torch.tensor(
                [float(st["accuracy_norm"]), float(st["prosodic_norm"]), float(st["total_norm"])],
                dtype=torch.float32,
            ),
        }


def collate_task_a_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    B = len(batch)
    L_max = max(int(x["gop_features"].shape[0]) for x in batch)
    W_max = max(int(x["word_acc_norm"].shape[0]) for x in batch)

    gop = torch.zeros((B, L_max, 12), dtype=torch.float32)
    emb = torch.zeros((B, L_max, 768), dtype=torch.float32)
    word_idx = torch.zeros((B, L_max), dtype=torch.long)
    phone_ids = torch.zeros((B, L_max), dtype=torch.long)
    phone_mask = torch.zeros((B, L_max), dtype=torch.bool)
    phone_raw = torch.zeros((B, L_max), dtype=torch.float32)
    phone_norm = torch.zeros((B, L_max), dtype=torch.float32)

    word_acc = torch.zeros((B, W_max), dtype=torch.float32)
    word_stress_lbl = torch.zeros((B, W_max), dtype=torch.float32)
    word_mask = torch.zeros((B, W_max), dtype=torch.bool)
    word_stress_mask = torch.zeros((B, W_max), dtype=torch.bool)
    sent_norm = torch.stack([x["sent_targets_norm"] for x in batch], dim=0)

    for i, item in enumerate(batch):
        L = int(item["gop_features"].shape[0])
        W = int(item["word_acc_norm"].shape[0])
        gop[i, :L] = item["gop_features"]
        emb[i, :L] = item["phone_embeddings"].float()
        word_idx[i, :L] = item["word_indices"]
        phone_ids[i, :L] = item["canonical_phone_ids"]
        phone_mask[i, :L] = True
        phone_raw[i, :L] = item["phone_targets_raw"]
        phone_norm[i, :L] = item["phone_targets_norm"]

        word_acc[i, :W] = item["word_acc_norm"]
        word_stress_lbl[i, :W] = item["word_stress_lbl"]
        word_mask[i, :W] = True
        word_stress_mask[i, :W] = item["word_stress_mask"]

    return {
        "gop_features": gop,
        "phone_embeddings": emb,
        "word_indices": word_idx,
        "canonical_phone_ids": phone_ids,
        "phone_mask": phone_mask,
        "phone_raw": phone_raw,
        "phone_norm": phone_norm,
        "word_acc_norm": word_acc,
        "word_stress_lbl": word_stress_lbl,
        "word_mask": word_mask,
        "word_stress_mask": word_stress_mask,
        "sent_norm": sent_norm,
    }


def pool_phones_to_words(
    phone_repr: torch.Tensor,
    word_indices: torch.Tensor,
    phone_mask: torch.Tensor,
    w_max: int,
) -> torch.Tensor:
    """Mean-pool `(B, L, D)` phoneme representations into `(B, W_max, D)` word representations."""
    B, L, D = phone_repr.shape
    masked_repr = phone_repr * phone_mask.unsqueeze(-1).float()
    word_sum = torch.zeros((B, w_max, D), device=phone_repr.device, dtype=phone_repr.dtype)
    word_cnt = torch.zeros((B, w_max, 1), device=phone_repr.device, dtype=phone_repr.dtype)
    idx_exp = word_indices.clamp(0, w_max - 1).unsqueeze(-1).expand(-1, -1, D)
    word_sum.scatter_add_(1, idx_exp, masked_repr)
    word_cnt.scatter_add_(1, word_indices.clamp(0, w_max - 1).unsqueeze(-1), phone_mask.unsqueeze(-1).float())
    return word_sum / word_cnt.clamp(min=1.0)


class AttentionPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.proj(x).squeeze(-1).masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class _MultiTaskHeadsMixin(nn.Module):
    def _init_heads(self, d_model: int, phone_loss: str) -> None:
        self.phone_loss = phone_loss
        phone_out_dim = 2 if phone_loss == "coral" else 1
        self.phone_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, phone_out_dim)
        )
        self.word_acc_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )
        self.word_stress_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )
        self.sent_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
            for _ in range(3)
        ])

    def _apply_phone_and_word_heads(
        self, phone_repr: torch.Tensor, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_out = self.phone_head(phone_repr)
        if self.phone_loss == "huber":
            p_out = torch.sigmoid(p_out.squeeze(-1))
        w_max = int(batch["word_mask"].shape[1])
        w_repr = pool_phones_to_words(phone_repr, batch["word_indices"], batch["phone_mask"], w_max)
        w_acc = torch.sigmoid(self.word_acc_head(w_repr).squeeze(-1))
        w_stress_logits = self.word_stress_head(w_repr).squeeze(-1)
        return p_out, w_acc, w_stress_logits


class TaskAModelA1(_MultiTaskHeadsMixin):
    """Baseline A1: Pure CTC-GOP + canonical phone ID MLP."""

    def __init__(self, phone_loss: str = "huber", d_model: int = 64):
        super().__init__()
        self.phone_emb = nn.Embedding(42, 16)
        self.encoder = nn.Sequential(
            nn.Linear(12 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.sent_pool = AttentionPool(d_model)
        self._init_heads(d_model, phone_loss)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        x = torch.cat([batch["gop_features"], self.phone_emb(batch["canonical_phone_ids"])], dim=-1)
        z = self.encoder(x) * batch["phone_mask"].unsqueeze(-1).float()
        p_out, w_acc, w_stress = self._apply_phone_and_word_heads(z, batch)
        s_repr = self.sent_pool(z, batch["phone_mask"])
        s_out = torch.sigmoid(torch.cat([h(s_repr) for h in self.sent_heads], dim=-1))
        return {"phone_out": p_out, "word_acc": w_acc, "word_stress_logits": w_stress, "sent_out": s_out}


class TaskAModelA2(_MultiTaskHeadsMixin):
    """Model A2: Frozen 768-dim phoneme embeddings + GOP multi-task MLP."""

    def __init__(self, phone_loss: str = "huber", d_model: int = 128):
        super().__init__()
        self.emb_proj = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, d_model), nn.GELU(), nn.Dropout(0.2)
        )
        self.phone_emb = nn.Embedding(42, 16)
        self.fuse = nn.Sequential(
            nn.Linear(d_model + 12 + 16, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.2)
        )
        self.mlp_block = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(d_model * 2, d_model)
        )
        self.norm = nn.LayerNorm(d_model)
        self.sent_pool = AttentionPool(d_model)
        self._init_heads(d_model, phone_loss)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        ac = self.emb_proj(batch["phone_embeddings"])
        x = self.fuse(torch.cat([ac, batch["gop_features"], self.phone_emb(batch["canonical_phone_ids"])], dim=-1))
        z = self.norm(x + self.mlp_block(x)) * batch["phone_mask"].unsqueeze(-1).float()
        p_out, w_acc, w_stress = self._apply_phone_and_word_heads(z, batch)
        s_repr = self.sent_pool(z, batch["phone_mask"])
        s_out = torch.sigmoid(torch.cat([h(s_repr) for h in self.sent_heads], dim=-1))
        return {"phone_out": p_out, "word_acc": w_acc, "word_stress_logits": w_stress, "sent_out": s_out}


class TaskAModelA3(_MultiTaskHeadsMixin):
    """Model A3: GOPT-inspired 2-layer multi-task Transformer over phoneme sequence."""

    def __init__(self, phone_loss: str = "huber", d_model: int = 128, num_layers: int = 2):
        super().__init__()
        self.emb_proj = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, d_model), nn.GELU(), nn.Dropout(0.2)
        )
        self.phone_emb = nn.Embedding(42, 16)
        self.fuse = nn.Sequential(
            nn.Linear(d_model + 12 + 16, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.2)
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=256)
        self.cls_tokens = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.2,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self._init_heads(d_model, phone_loss)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        B = batch["phone_embeddings"].shape[0]
        ac = self.emb_proj(batch["phone_embeddings"])
        x = self.fuse(torch.cat([ac, batch["gop_features"], self.phone_emb(batch["canonical_phone_ids"])], dim=-1))
        x = self.pos_enc(x)
        seq = torch.cat([self.cls_tokens.expand(B, -1, -1), x], dim=1)
        cls_mask = torch.ones((B, 3), device=x.device, dtype=torch.bool)
        full_mask = torch.cat([cls_mask, batch["phone_mask"]], dim=1)
        out = self.transformer(seq, src_key_padding_mask=~full_mask)
        cls_out = out[:, :3, :]
        phone_z = out[:, 3:, :] * batch["phone_mask"].unsqueeze(-1).float()
        p_out, w_acc, w_stress = self._apply_phone_and_word_heads(phone_z, batch)
        s_out = torch.sigmoid(torch.cat([self.sent_heads[k](cls_out[:, k, :]) for k in range(3)], dim=-1))
        return {"phone_out": p_out, "word_acc": w_acc, "word_stress_logits": w_stress, "sent_out": s_out}


def build_task_a_model(arch: str, phone_loss: str = "huber") -> nn.Module:
    if arch == "a1":
        return TaskAModelA1(phone_loss=phone_loss)
    if arch == "a2":
        return TaskAModelA2(phone_loss=phone_loss)
    if arch == "a3":
        return TaskAModelA3(phone_loss=phone_loss)
    raise ValueError(f"Unsupported Task A model: {arch}")


def compute_multitask_loss(
    preds: dict[str, torch.Tensor],
    batch: dict[str, Any],
    phone_loss_mode: str = "huber",
) -> tuple[torch.Tensor, dict[str, float]]:
    # 1. Sentence losses (accuracy, prosodic, total in [0, 1])
    loss_sent = F.smooth_l1_loss(preds["sent_out"], batch["sent_norm"], beta=0.1)

    # 2. Word accuracy loss
    wm = batch["word_mask"]
    loss_word = F.smooth_l1_loss(preds["word_acc"][wm], batch["word_acc_norm"][wm], beta=0.1)

    # 3. Masked word stress loss (weight 0.1)
    sm = batch["word_stress_mask"]
    if sm.any():
        loss_stress = F.binary_cross_entropy_with_logits(
            preds["word_stress_logits"][sm], batch["word_stress_lbl"][sm]
        )
    else:
        loss_stress = preds["word_stress_logits"].sum() * 0.0

    # 4. Phoneme accuracy loss (upweight < 2.0 phones by 2.5x)
    pm = batch["phone_mask"]
    p_raw = batch["phone_raw"][pm]
    p_norm = batch["phone_norm"][pm]
    sample_w = torch.where(p_raw < 2.0, torch.full_like(p_raw, 2.5), torch.ones_like(p_raw))

    if phone_loss_mode == "coral":
        logits = preds["phone_out"][pm]  # (N, 2)
        t0 = (p_raw > 0.5).float()
        t1 = (p_raw > 1.5).float()
        targets_ord = torch.stack([t0, t1], dim=-1)
        bce = F.binary_cross_entropy_with_logits(logits, targets_ord, reduction="none").mean(dim=-1)
        loss_phone = (bce * sample_w).mean()
    else:
        pred_p = preds["phone_out"][pm]
        huber = F.smooth_l1_loss(pred_p, p_norm, beta=0.1, reduction="none")
        loss_phone = (huber * sample_w).mean()

    total = loss_sent + 0.5 * loss_word + loss_phone + 0.1 * loss_stress
    return total, {
        "sent": float(loss_sent.item()),
        "word": float(loss_word.item()),
        "phone": float(loss_phone.item()),
        "stress": float(loss_stress.item()),
    }
