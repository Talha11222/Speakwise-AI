"""
Standalone Task B Pronunciation Inference Service (CPU, offline-safe).

Combines:
1. Frozen Stage 2 Wav2Vec2ForCTC (`best_ctc_foundation`, 42-token ARPAbet vocab).
2. Pure-NumPy/PyTorch Viterbi CTC forced aligner (no torchaudio dependency).
3. Offline-safe CMUdict + g2p_en G2P phone resolver.
4. 3-seed TaskBDualHeadModel ("bilstm") probability ensemble for per-phone
   CORRECT / SUBSTITUTION / DELETION detection and inter-phone ADDITION detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2ForCTC

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINTS_DIR = REPO_ROOT / "pronunciation_research" / "checkpoints"
DEFAULT_CTC_DIR = DEFAULT_CHECKPOINTS_DIR / "best_ctc_foundation"
DEFAULT_BILSTM_DIR = DEFAULT_CHECKPOINTS_DIR / "task_b_bilstm"
DEFAULT_TASK_A_DIR = DEFAULT_CHECKPOINTS_DIR / "task_a_a3"
DEFAULT_BILSTM_FILENAMES = (
    "bilstm_seed42_best.pt",
    "bilstm_seed123_best.pt",
    "bilstm_seed777_best.pt",
)
DEFAULT_TASK_A_FILENAMES = (
    "a3_seed42_best.pt",
    "a3_seed123_best.pt",
    "a3_seed777_best.pt",
)
TASK_A_MODEL_VERSION = "task_a_a3_3seed_v1"

PHONE_ID_START = 3
PHONE_ID_END = 42  # exclusive (IDs 3..41 are 39 stress-stripped ARPAbet phones)
TARGET_SAMPLE_RATE = 16000
FRAME_STRIDE_SEC = 0.020  # wav2vec2-base 50 Hz frame rate
STRESS_DIGIT_RE = re.compile(r"[012]$")
WORD_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

DEFAULT_MODEL_HPARAMS: dict[str, Any] = {
    "vocab_size": 42,
    "num_segment_samples": 7,
    "wav2vec_dim": 768,
    "phone_gop_dim": 9,
    "boundary_gop_dim": 5,
    "phone_emb_dim": 32,
    "acoustic_proj_dim": 224,
    "boundary_acoustic_proj_dim": 128,
    "d_model": 256,
    "bilstm": {
        "num_layers": 2,
        "hidden_dim_per_dir": 128,
        "dropout": 0.2,
    },
    "head_hidden_dim": 128,
    "head_dropout": 0.2,
}


class PronunciationInferenceError(RuntimeError):
    """Controlled error raised for invalid audio, missing weights, or failed alignment."""


@dataclass(frozen=True)
class PhonePrediction:
    index: int
    canonical_phone: str
    word: str
    word_index: int
    start_sec: float
    end_sec: float
    raw_label: str
    gated_label: str
    error_prob: float
    prob_correct: float
    prob_substitution: float
    prob_deletion: float
    top_alternative_phone: Optional[str]


@dataclass(frozen=True)
class BoundaryPrediction:
    boundary_index: int
    addition_prob: float
    is_addition: bool


@dataclass(frozen=True)
class WordPronunciationSummary:
    word_index: int
    word: str
    canonical_phones: list[str]
    error_count: int
    has_error: bool
    max_error_prob: float
    mean_error_prob: float
    phones: list[PhonePrediction]


@dataclass(frozen=True)
class PronunciationInferenceResult:
    status: str
    transcript: str
    duration_sec: float
    num_frames: int
    min_error_prob: float
    ensemble_b2_threshold: float
    phones: list[PhonePrediction] = field(default_factory=list)
    boundaries: list[BoundaryPrediction] = field(default_factory=list)
    words: list[WordPronunciationSummary] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    reason: Optional[str] = None
    task_a_accuracy_score: Optional[float] = None
    task_a_prosodic_score: Optional[float] = None
    task_a_total_score: Optional[float] = None
    task_a_model_version: Optional[str] = None


class TaskBDualHeadModel(nn.Module):
    """Exact Step 2/3 BiLSTM dual-head architecture (`strict=True` checkpoint compatible)."""

    def __init__(self, hparams: dict[str, Any]):
        super().__init__()
        d_model = int(hparams["d_model"])
        ac_proj = int(hparams["acoustic_proj_dim"])
        b_ac_proj = int(hparams["boundary_acoustic_proj_dim"])
        emb_dim = int(hparams["phone_emb_dim"])
        head_hidden = int(hparams["head_hidden_dim"])
        head_drop = float(hparams["head_dropout"])

        self.segment_pool_logits = nn.Parameter(
            torch.zeros(int(hparams["num_segment_samples"]))
        )
        self.phone_emb = nn.Embedding(int(hparams["vocab_size"]), emb_dim)
        self.phone_ac_proj = nn.Sequential(
            nn.LayerNorm(int(hparams["wav2vec_dim"])),
            nn.Linear(int(hparams["wav2vec_dim"]), ac_proj),
            nn.GELU(),
            nn.Dropout(head_drop),
        )
        self.input_proj = nn.Sequential(
            nn.Linear(ac_proj + int(hparams["phone_gop_dim"]) + emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(head_drop),
        )
        cfg = hparams["bilstm"]
        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size=int(cfg["hidden_dim_per_dir"]),
            num_layers=int(cfg["num_layers"]),
            batch_first=True,
            bidirectional=True,
            dropout=float(cfg["dropout"]) if int(cfg["num_layers"]) > 1 else 0.0,
        )
        self.enc_norm = nn.LayerNorm(d_model)
        self.head_b1 = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(head_drop),
            nn.Linear(head_hidden, 3),
        )
        self.bos_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.boundary_ac_proj = nn.Sequential(
            nn.LayerNorm(int(hparams["wav2vec_dim"])),
            nn.Linear(int(hparams["wav2vec_dim"]), b_ac_proj),
            nn.GELU(),
            nn.Dropout(head_drop),
        )
        self.head_b2 = nn.Sequential(
            nn.Linear(
                d_model * 2 + b_ac_proj + int(hparams["boundary_gop_dim"]),
                head_hidden,
            ),
            nn.GELU(),
            nn.Dropout(head_drop),
            nn.Linear(head_hidden, 1),
        )

    def forward(
        self,
        phone_hidden: torch.Tensor,
        phone_scalars: torch.Tensor,
        canonical_ids: torch.Tensor,
        boundary_hidden: torch.Tensor,
        boundary_scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-utterance or padded forward pass (`B=1`, `L` phones, `L+1` boundaries)."""
        B, L_max, _, _ = phone_hidden.shape
        seg_w = F.softmax(self.segment_pool_logits, dim=0).view(1, 1, -1, 1)
        pooled_ac = (phone_hidden * seg_w).sum(dim=2)
        x = torch.cat(
            [
                self.phone_ac_proj(pooled_ac),
                phone_scalars,
                self.phone_emb(canonical_ids),
            ],
            dim=-1,
        )
        x = self.input_proj(x)
        enc_out, _ = self.encoder(x)
        z = self.enc_norm(x + enc_out)
        logits_b1 = self.head_b1(z)

        left_ctx = torch.zeros((B, L_max + 1, z.size(-1)), device=z.device, dtype=z.dtype)
        left_ctx[:, 0:1, :] = self.bos_token.expand(B, 1, -1)
        left_ctx[:, 1:, :] = z

        right_ctx = torch.zeros((B, L_max + 1, z.size(-1)), device=z.device, dtype=z.dtype)
        right_ctx[:, :L_max, :] = z
        right_ctx[:, L_max, :] = self.eos_token.squeeze(0).squeeze(0)

        b_ac = self.boundary_ac_proj(boundary_hidden)
        b_feat = torch.cat([left_ctx, right_ctx, b_ac, boundary_scalars], dim=-1)
        logits_b2 = self.head_b2(b_feat).squeeze(-1)
        return logits_b1, logits_b2


def _pool_phones_to_words(
    phone_repr: torch.Tensor,
    word_indices: torch.Tensor,
    phone_mask: torch.Tensor,
    w_max: int,
) -> torch.Tensor:
    B, _, D = phone_repr.shape
    masked_repr = phone_repr * phone_mask.unsqueeze(-1).float()
    word_sum = torch.zeros((B, w_max, D), device=phone_repr.device, dtype=phone_repr.dtype)
    word_cnt = torch.zeros((B, w_max, 1), device=phone_repr.device, dtype=phone_repr.dtype)
    idx_exp = word_indices.clamp(0, w_max - 1).unsqueeze(-1).expand(-1, -1, D)
    word_sum.scatter_add_(1, idx_exp, masked_repr)
    word_cnt.scatter_add_(
        1,
        word_indices.clamp(0, w_max - 1).unsqueeze(-1),
        phone_mask.unsqueeze(-1).float(),
    )
    return word_sum / word_cnt.clamp(min=1.0)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TaskAModelA3(nn.Module):
    """Self-contained GOPT-inspired Task A A3 Transformer (`strict=True` checkpoint compatible)."""

    def __init__(self, phone_loss: str = "huber", d_model: int = 128, num_layers: int = 2):
        super().__init__()
        self.phone_loss = phone_loss
        self.emb_proj = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, d_model), nn.GELU(), nn.Dropout(0.2)
        )
        self.phone_emb = nn.Embedding(42, 16)
        self.fuse = nn.Sequential(
            nn.Linear(d_model + 12 + 16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=256)
        self.cls_tokens = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=256,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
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
        self.sent_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
                for _ in range(3)
            ]
        )

    def forward(
        self,
        phone_embeddings: torch.Tensor,
        gop_features: torch.Tensor,
        canonical_phone_ids: torch.Tensor,
        phone_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns `[accuracy, prosodic, total]` normalized `[0, 1]` sentence predictions `(B, 3)`."""
        B = phone_embeddings.shape[0]
        ac = self.emb_proj(phone_embeddings)
        x = self.fuse(
            torch.cat([ac, gop_features, self.phone_emb(canonical_phone_ids)], dim=-1)
        )
        x = self.pos_enc(x)
        seq = torch.cat([self.cls_tokens.expand(B, -1, -1), x], dim=1)
        cls_mask = torch.ones((B, 3), device=x.device, dtype=torch.bool)
        full_mask = torch.cat([cls_mask, phone_mask], dim=1)
        out = self.transformer(seq, src_key_padding_mask=~full_mask)
        cls_out = out[:, :3, :]
        return torch.sigmoid(
            torch.cat([self.sent_heads[k](cls_out[:, k, :]) for k in range(3)], dim=-1)
        )


class OfflineSafeG2PResolver:
    """
    Converts English words into stress-stripped 39-phone ARPAbet sequences.
    Uses NLTK CMUdict + g2p_en when cached locally, and falls back cleanly to
    g2p_en's bundled neural predictor (`checkpoint20.npz`) when offline without
    downloaded NLTK corpora.
    """

    def __init__(self, valid_phones: set[str], lexicon_path: Optional[Path] = None):
        self._valid_phones = valid_phones
        self._lexicon: dict[str, list[tuple[str, Optional[int]]]] = {}
        self._g2p_full: Any = None
        self._g2p_neural: Any = None

        if lexicon_path is not None and lexicon_path.exists():
            self._load_lexicon_file(lexicon_path)

        self._init_g2p()

    def _load_lexicon_file(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            word = parts[0].lower()
            parsed = [self._strip_stress_with_digit(p) for p in parts[1:]]
            filtered = [(cp, st) for cp, st in parsed if cp in self._valid_phones]
            if filtered and word not in self._lexicon:
                self._lexicon[word] = filtered

    def _init_g2p(self) -> None:
        try:
            import nltk

            has_cmu = False
            has_tagger = False
            try:
                nltk.data.find("corpora/cmudict.zip")
                has_cmu = True
            except LookupError:
                pass
            try:
                nltk.data.find("taggers/averaged_perceptron_tagger.zip")
                has_tagger = True
            except LookupError:
                pass

            from g2p_en.g2p import G2p  # type: ignore

            if has_cmu and has_tagger:
                self._g2p_full = G2p()
                return

            # Offline fallback: instantiate G2p neural model without NLTK downloads
            g2p_obj = G2p.__new__(G2p)
            g2p_obj.graphemes = ["<pad>", "<unk>", "</s>"] + list("abcdefghijklmnopqrstuvwxyz")
            g2p_obj.phonemes = [
                "<pad>", "<unk>", "<s>", "</s>",
                "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2",
                "AO0", "AO1", "AO2", "AW0", "AW1", "AW2", "AY0", "AY1", "AY2",
                "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2",
                "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2",
                "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG",
                "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH",
                "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1", "UW2",
                "V", "W", "Y", "Z", "ZH",
            ]
            g2p_obj.g2idx = {g: idx for idx, g in enumerate(g2p_obj.graphemes)}
            g2p_obj.idx2g = {idx: g for idx, g in enumerate(g2p_obj.graphemes)}
            g2p_obj.p2idx = {p: idx for idx, p in enumerate(g2p_obj.phonemes)}
            g2p_obj.idx2p = {idx: p for idx, p in enumerate(g2p_obj.phonemes)}
            g2p_obj.load_variables()
            self._g2p_neural = g2p_obj
        except Exception as exc:
            logger.warning("G2P initialization degraded: %s", type(exc).__name__)

    @staticmethod
    def _strip_stress(phone: str) -> str:
        return STRESS_DIGIT_RE.sub("", phone.strip().upper())

    @staticmethod
    def _strip_stress_with_digit(phone: str) -> tuple[str, Optional[int]]:
        clean = phone.strip().upper()
        m = STRESS_DIGIT_RE.search(clean)
        if m:
            return STRESS_DIGIT_RE.sub("", clean), int(m.group(0))
        return clean, None

    def word_to_phones_with_stress(self, word: str) -> list[tuple[str, Optional[int]]]:
        clean = word.lower().strip()
        if not clean:
            return []
        if clean in self._lexicon:
            return list(self._lexicon[clean])

        raw_phones: list[str] = []
        if self._g2p_full is not None:
            raw_phones = [p for p in self._g2p_full(clean) if p.strip()]
        elif self._g2p_neural is not None:
            alpha_only = re.sub(r"[^a-z]", "", clean)
            if alpha_only:
                raw_phones = list(self._g2p_neural.predict(alpha_only))

        out: list[tuple[str, Optional[int]]] = []
        for p in raw_phones:
            cp, st = self._strip_stress_with_digit(p)
            if cp in self._valid_phones:
                out.append((cp, st))
        return out

    def word_to_phones(self, word: str) -> list[str]:
        return [cp for cp, _ in self.word_to_phones_with_stress(word)]


def decode_wav_bytes_to_16khz_mono(wav_bytes: bytes) -> tuple[np.ndarray, float]:
    """
    Decodes uncompressed RIFF/WAVE PCM (16-bit) or IEEE float (32-bit) bytes into
    a mono 16 kHz float32 waveform in [-1.0, 1.0] and returns `(samples, duration_sec)`.
    """
    size = len(wav_bytes)
    if size < 44 or wav_bytes[0:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise PronunciationInferenceError("Invalid WAV payload: missing RIFF/WAVE header.")

    offset = 12
    audio_format = 0
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_bytes = b""

    while offset + 8 <= size:
        chunk_id = wav_bytes[offset : offset + 4]
        (chunk_size,) = struct.unpack_from("<I", wav_bytes, offset + 4)
        body_start = offset + 8
        if chunk_id == b"fmt " and chunk_size >= 16 and body_start + 16 <= size:
            audio_format, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                "<HHIIHH", wav_bytes, body_start
            )
        elif chunk_id == b"data":
            data_bytes = wav_bytes[body_start : min(size, body_start + chunk_size)]
            break
        offset = body_start + chunk_size + (chunk_size % 2)

    if not data_bytes or sample_rate <= 0 or channels <= 0:
        raise PronunciationInferenceError("Corrupted or empty WAV data chunk.")

    if audio_format == 1 and bits_per_sample == 16:
        pcm = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_format == 3 and bits_per_sample == 32:
        pcm = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32)
    else:
        raise PronunciationInferenceError(
            f"Unsupported WAV format (format={audio_format}, bits={bits_per_sample})."
        )

    if channels > 1:
        usable = (len(pcm) // channels) * channels
        pcm = pcm[:usable].reshape(-1, channels).mean(axis=1)

    duration_sec = float(len(pcm)) / float(sample_rate)
    if sample_rate != TARGET_SAMPLE_RATE and len(pcm) > 1:
        new_len = max(1, int(round(len(pcm) * TARGET_SAMPLE_RATE / float(sample_rate))))
        old_idx = np.linspace(0.0, len(pcm) - 1, num=len(pcm), dtype=np.float64)
        new_idx = np.linspace(0.0, len(pcm) - 1, num=new_len, dtype=np.float64)
        pcm = np.interp(new_idx, old_idx, pcm).astype(np.float32)

    return pcm, duration_sec


def viterbi_ctc_forced_align(
    log_probs: np.ndarray,
    target_ids: list[int],
    blank_id: int = 0,
) -> Optional[list[tuple[int, int]]]:
    """
    Pure-NumPy Viterbi CTC forced alignment matching `torchaudio.functional.forced_align`.
    Returns inclusive frame spans `[(start_frame, end_frame), ...]` for each token in
    `target_ids`, or `None` if `T < L` or alignment fails.
    """
    T = int(log_probs.shape[0])
    L = len(target_ids)
    if L == 0 or T < L:
        return None

    S = 2 * L + 1
    states = np.empty(S, dtype=np.int32)
    states[0::2] = blank_id
    states[1::2] = np.asarray(target_ids, dtype=np.int32)

    neg_inf = -1e30
    dp = np.full(S, neg_inf, dtype=np.float64)
    dp[0] = float(log_probs[0, blank_id])
    dp[1] = float(log_probs[0, states[1]])
    backptr = np.zeros((T, S), dtype=np.int32)

    skip_mask = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if states[s] != blank_id and states[s] != states[s - 2]:
            skip_mask[s] = True

    idx_all = np.arange(S)
    for t in range(1, T):
        emit = log_probs[t, states]
        c0 = dp.copy()
        c1 = np.full(S, neg_inf, dtype=np.float64)
        c1[1:] = dp[:-1]
        c2 = np.full(S, neg_inf, dtype=np.float64)
        c2[2:] = np.where(skip_mask[2:], dp[:-2], neg_inf)

        stacked = np.stack([c0, c1, c2], axis=0)
        best_choice = np.argmax(stacked, axis=0)
        dp = stacked[best_choice, idx_all] + emit
        backptr[t] = idx_all - best_choice

    cur = (S - 1) if dp[S - 1] >= dp[S - 2] else (S - 2)
    if dp[cur] <= neg_inf / 2.0:
        return None

    path = np.empty(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = cur
        if t > 0:
            cur = int(backptr[t, cur])

    spans: list[tuple[int, int]] = []
    for i in range(L):
        s_idx = 2 * i + 1
        frames = np.where(path == s_idx)[0]
        if len(frames) == 0:
            return None
        spans.append((int(frames[0]), int(frames[-1])))
    return spans


class TaskBPronunciationService:
    """Thread-safe lazy CPU inference wrapper for Task B + Task A pronunciation assessment."""

    def __init__(
        self,
        ctc_model_dir: Optional[Path] = None,
        bilstm_dir: Optional[Path] = None,
        bilstm_filenames: tuple[str, ...] = DEFAULT_BILSTM_FILENAMES,
        task_a_dir: Optional[Path] = None,
        task_a_filenames: tuple[str, ...] = DEFAULT_TASK_A_FILENAMES,
        min_error_prob: float = 0.55,
    ):
        env_ctc = os.environ.get("PRONUNCIATION_CTC_MODEL_DIR", "").strip()
        env_bilstm = os.environ.get("PRONUNCIATION_BILSTM_DIR", "").strip()
        env_task_a = os.environ.get("PRONUNCIATION_TASK_A_DIR", "").strip()

        self.ctc_model_dir = Path(env_ctc) if env_ctc else (ctc_model_dir or DEFAULT_CTC_DIR)
        self.bilstm_dir = Path(env_bilstm) if env_bilstm else (bilstm_dir or DEFAULT_BILSTM_DIR)
        self.bilstm_filenames = bilstm_filenames
        self.task_a_dir = Path(env_task_a) if env_task_a else (task_a_dir or DEFAULT_TASK_A_DIR)
        self.task_a_filenames = task_a_filenames
        self.min_error_prob = float(min_error_prob)

        self._loaded = False
        self._vocab: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        self._ctc_model: Optional[Wav2Vec2ForCTC] = None
        self._bilstm_models: list[tuple[TaskBDualHeadModel, dict[str, torch.Tensor], dict[str, torch.Tensor], float]] = []
        self._task_a_models: list[tuple[TaskAModelA3, dict[str, torch.Tensor]]] = []
        self._ensemble_b2_threshold: float = 0.5
        self._g2p: Optional[OfflineSafeG2PResolver] = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        vocab_path = self.ctc_model_dir / "vocab.json"
        if not vocab_path.exists():
            raise PronunciationInferenceError(f"Missing CTC vocab.json at {vocab_path}")
        self._vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        self._id_to_token = {v: k for k, v in self._vocab.items()}

        valid_phones = {
            tok for tok, idx in self._vocab.items()
            if PHONE_ID_START <= idx < PHONE_ID_END
        }
        lex_candidate = (
            REPO_ROOT
            / "pronunciation_research"
            / "datasets"
            / "speechocean762"
            / "extracted"
            / "speechocean762"
            / "resource"
            / "lexicon.txt"
        )
        self._g2p = OfflineSafeG2PResolver(
            valid_phones=valid_phones,
            lexicon_path=lex_candidate if lex_candidate.exists() else None,
        )

        ctc = Wav2Vec2ForCTC.from_pretrained(str(self.ctc_model_dir), local_files_only=True)
        ctc.eval()
        for p in ctc.parameters():
            p.requires_grad_(False)
        self._ctc_model = ctc

        models = []
        thresholds = []
        for fname in self.bilstm_filenames:
            ckpt_path = self.bilstm_dir / fname
            if not ckpt_path.exists():
                raise PronunciationInferenceError(f"Missing BiLSTM checkpoint at {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = TaskBDualHeadModel(DEFAULT_MODEL_HPARAMS)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            models.append((
                model,
                ckpt["phone_scaler"],
                ckpt["boundary_scaler"],
                float(ckpt.get("train_calibrated_b2_threshold", 0.5)),
            ))
            thresholds.append(float(ckpt.get("train_calibrated_b2_threshold", 0.5)))

        self._bilstm_models = models
        self._ensemble_b2_threshold = float(sum(thresholds) / len(thresholds))

        task_a_models: list[tuple[TaskAModelA3, dict[str, torch.Tensor]]] = []
        task_a_paths = [self.task_a_dir / fname for fname in self.task_a_filenames]
        if all(p.is_file() for p in task_a_paths):
            for ckpt_path in task_a_paths:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                a3_model = TaskAModelA3(phone_loss=ckpt.get("phone_loss", "huber"))
                a3_model.load_state_dict(ckpt["model_state_dict"], strict=True)
                a3_model.eval()
                for p in a3_model.parameters():
                    p.requires_grad_(False)
                task_a_models.append((a3_model, ckpt["gop_scaler"]))
        else:
            logger.warning(
                "Task A A3 checkpoints not found under %s; degrading gracefully to Task B-only.",
                self.task_a_dir,
            )
        self._task_a_models = task_a_models
        self._loaded = True

    def _transcript_to_phones(
        self, transcript: str
    ) -> tuple[list[str], list[int], list[tuple[int, str]], list[float]]:
        assert self._g2p is not None
        tokens = WORD_TOKEN_RE.findall(transcript)
        phones: list[str] = []
        phone_ids: list[int] = []
        word_refs: list[tuple[int, str]] = []
        stress_flags: list[float] = []
        for w_idx, w in enumerate(tokens):
            w_phones = self._g2p.word_to_phones_with_stress(w)
            for p, st in w_phones:
                phones.append(p)
                phone_ids.append(self._vocab[p])
                word_refs.append((w_idx, w))
                stress_flags.append(-1.0 if st is None else float(st))
        return phones, phone_ids, word_refs, stress_flags

    @staticmethod
    def _extract_features(
        log_probs: torch.Tensor,
        hidden: torch.Tensor,
        canonical_ids: list[int],
        spans: list[tuple[int, int]],
        stress_flags: list[float],
        ctx_half: int = 2,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], torch.Tensor, torch.Tensor]:
        T = int(log_probs.shape[0])
        L = len(canonical_ids)
        probs = log_probs.exp()
        frame_entropy = -(probs * log_probs).sum(dim=-1)
        phone_probs = probs[:, PHONE_ID_START:PHONE_ID_END]
        phone_log_probs = log_probs[:, PHONE_ID_START:PHONE_ID_END]
        blank_probs = probs[:, 0]
        max_all_phone_lp, _ = phone_log_probs.max(dim=-1)
        argmax_phone_id = phone_log_probs.argmax(dim=-1) + PHONE_ID_START

        durs = [max(1, e - s + 1) for s, e in spans]
        mean_dur = max(float(sum(durs)) / max(len(durs), 1), 1.0)

        phone_hidden = torch.zeros((L, 7, 768), dtype=torch.float32)
        phone_scalars = torch.zeros((L, 9), dtype=torch.float32)
        task_a_gop = torch.zeros((L, 12), dtype=torch.float32)
        task_a_emb = torch.zeros((L, 768), dtype=torch.float32)
        top_alt_ids: list[int] = []

        for i, (s, e) in enumerate(spans):
            sample_idx = torch.linspace(s, e, steps=7).round().long().clamp(0, T - 1)
            phone_hidden[i] = hidden[sample_idx].to(torch.float32)
            task_a_emb[i] = hidden[s : e + 1].mean(dim=0).to(torch.float32)

            cid = canonical_ids[i]
            seg_lp_c = log_probs[s : e + 1, cid]
            seg_max_lp = max_all_phone_lp[s : e + 1]
            gop_max = float((seg_lp_c - seg_max_lp).mean().item())

            seg_phone_lp = phone_log_probs[s : e + 1].clone()
            seg_phone_lp[:, cid - PHONE_ID_START] = -1e9
            seg_competitor_lp, _ = seg_phone_lp.max(dim=-1)
            gop_margin = float((seg_lp_c - seg_competitor_lp).mean().item())
            alt_rel_id = int(seg_phone_lp.mean(dim=0).argmax().item())
            top_alt_ids.append(alt_rel_id + PHONE_ID_START)

            gop_std = float(seg_lp_c.std(unbiased=False).item()) if (e - s + 1) > 1 else 0.0
            mean_blank = float(blank_probs[s : e + 1].mean().item())
            max_c_prob = float(seg_lp_c.exp().max().item())
            mean_ent = float(frame_entropy[s : e + 1].mean().item())
            dur_f = float(e - s + 1)
            dur_log = math.log1p(e - s + 1)
            rel_dur = dur_f / mean_dur
            top1_match = float((argmax_phone_id[s : e + 1] == cid).float().mean().item())

            phone_scalars[i] = torch.tensor(
                [gop_max, gop_margin, gop_std, mean_blank, max_c_prob, mean_ent, dur_log, rel_dur, top1_match],
                dtype=torch.float32,
            )
            task_a_gop[i] = torch.tensor(
                [
                    float(seg_lp_c.mean().item()),
                    float(seg_max_lp.max().item()),
                    gop_max,
                    gop_margin,
                    mean_ent,
                    mean_blank,
                    dur_f,
                    dur_f * FRAME_STRIDE_SEC,
                    float(s) / float(max(T, 1)),
                    float(e + 1) / float(max(T, 1)),
                    float(cid),
                    stress_flags[i],
                ],
                dtype=torch.float32,
            )

        boundary_hidden = torch.zeros((L + 1, 768), dtype=torch.float32)
        boundary_scalars = torch.zeros((L + 1, 5), dtype=torch.float32)
        for k in range(L + 1):
            if k == 0:
                gs, ge, anchor = 0, spans[0][0] - 1, spans[0][0]
            elif k == L:
                gs, ge, anchor = spans[L - 1][1] + 1, T - 1, spans[L - 1][1]
            else:
                gs, ge, anchor = spans[k - 1][1] + 1, spans[k][0] - 1, spans[k - 1][1]
            gap_len = max(0, ge - gs + 1)
            if gap_len > 0:
                ws, we = gs, ge
            else:
                ws, we = max(0, anchor - ctx_half), min(T - 1, anchor + ctx_half)

            boundary_hidden[k] = hidden[ws : we + 1].mean(dim=0).to(torch.float32)
            win_phone_probs = phone_probs[ws : we + 1]
            boundary_scalars[k] = torch.tensor(
                [
                    math.log1p(gap_len),
                    float(win_phone_probs.max().item()),
                    float(win_phone_probs.sum(dim=-1).mean().item()),
                    float(blank_probs[ws : we + 1].mean().item()),
                    float(frame_entropy[ws : we + 1].mean().item()),
                ],
                dtype=torch.float32,
            )

        return phone_hidden, phone_scalars, boundary_hidden, boundary_scalars, top_alt_ids, task_a_gop, task_a_emb

    def infer_wav_bytes(
        self,
        wav_bytes: bytes,
        transcript: str,
        min_error_prob: Optional[float] = None,
    ) -> PronunciationInferenceResult:
        t0 = time.perf_counter()
        self._ensure_loaded()
        assert self._ctc_model is not None

        gate = self.min_error_prob if min_error_prob is None else float(min_error_prob)
        pcm, duration_sec = decode_wav_bytes_to_16khz_mono(wav_bytes)
        if len(pcm) < 400:
            return PronunciationInferenceResult(
                status="UNAVAILABLE",
                transcript=transcript,
                duration_sec=duration_sec,
                num_frames=0,
                min_error_prob=gate,
                ensemble_b2_threshold=self._ensemble_b2_threshold,
                reason="Audio too short for CTC pronunciation inference.",
            )

        phones, phone_ids, word_refs, stress_flags = self._transcript_to_phones(transcript)
        if not phone_ids:
            return PronunciationInferenceResult(
                status="UNAVAILABLE",
                transcript=transcript,
                duration_sec=duration_sec,
                num_frames=0,
                min_error_prob=gate,
                ensemble_b2_threshold=self._ensemble_b2_threshold,
                reason="Transcript produced no valid ARPAbet phonemes.",
            )

        mean = float(pcm.mean())
        std = float(np.sqrt(pcm.var() + 1e-7))
        norm_wav = torch.from_numpy((pcm - mean) / std).unsqueeze(0)

        t_ctc0 = time.perf_counter()
        with torch.no_grad():
            out = self._ctc_model(norm_wav, output_hidden_states=True)
            log_probs = F.log_softmax(out.logits[0], dim=-1)
            hidden = out.hidden_states[-1][0]
        t_ctc1 = time.perf_counter()

        T = int(log_probs.shape[0])
        t_align0 = time.perf_counter()
        spans = viterbi_ctc_forced_align(log_probs.numpy(), phone_ids, blank_id=0)
        if spans is None:
            return PronunciationInferenceResult(
                status="UNAVAILABLE",
                transcript=transcript,
                duration_sec=duration_sec,
                num_frames=T,
                min_error_prob=gate,
                ensemble_b2_threshold=self._ensemble_b2_threshold,
                reason=f"CTC forced alignment failed (T={T}, L={len(phone_ids)}).",
            )

        p_hid, p_scal, b_hid, b_scal, top_alt_ids, task_a_gop, task_a_emb = self._extract_features(
            log_probs, hidden, phone_ids, spans, stress_flags
        )
        t_align1 = time.perf_counter()

        t_bi0 = time.perf_counter()
        cid_tensor = torch.tensor(phone_ids, dtype=torch.long).unsqueeze(0)
        p_hid_b = p_hid.unsqueeze(0)
        b_hid_b = b_hid.unsqueeze(0)

        ens_pb1 = torch.zeros((len(phone_ids), 3), dtype=torch.float32)
        ens_pb2 = torch.zeros((len(phone_ids) + 1,), dtype=torch.float32)
        with torch.no_grad():
            for model, p_scaler, b_scaler, _ in self._bilstm_models:
                ps = ((p_scal - p_scaler["mean"].float()) / p_scaler["std"].float()).clamp(-10.0, 10.0).unsqueeze(0)
                bs = ((b_scal - b_scaler["mean"].float()) / b_scaler["std"].float()).clamp(-10.0, 10.0).unsqueeze(0)
                lb1, lb2 = model(p_hid_b, ps, cid_tensor, b_hid_b, bs)
                ens_pb1 += F.softmax(lb1[0], dim=-1)
                ens_pb2 += torch.sigmoid(lb2[0])

        n_models = float(len(self._bilstm_models))
        ens_pb1 /= n_models
        ens_pb2 /= n_models
        t_bi1 = time.perf_counter()

        t_a0 = time.perf_counter()
        task_a_acc: Optional[float] = None
        task_a_pros: Optional[float] = None
        task_a_tot: Optional[float] = None
        task_a_ver: Optional[str] = None
        if self._task_a_models:
            a3_len = min(len(phone_ids), 256)
            a3_emb_b = task_a_emb[:a3_len].unsqueeze(0)
            a3_cid_b = cid_tensor[:, :a3_len]
            a3_mask_b = torch.ones((1, a3_len), dtype=torch.bool)
            ens_a3 = torch.zeros((3,), dtype=torch.float32)
            with torch.no_grad():
                for a3_model, gop_scaler in self._task_a_models:
                    gop_scaled = task_a_gop[:a3_len].clone()
                    gop_scaled[:, :10] = (
                        (gop_scaled[:, :10] - gop_scaler["mean"].float())
                        / gop_scaler["std"].float()
                    ).clamp(-10.0, 10.0)
                    sent_pred = a3_model(a3_emb_b, gop_scaled.unsqueeze(0), a3_cid_b, a3_mask_b)
                    ens_a3 += sent_pred[0]
            ens_a3 = (ens_a3 / float(len(self._task_a_models))).clamp(0.0, 1.0)
            if torch.isfinite(ens_a3).all():
                task_a_acc = round(float(ens_a3[0].item()) * 100.0, 2)
                task_a_pros = round(float(ens_a3[1].item()) * 100.0, 2)
                task_a_tot = round(float(ens_a3[2].item()) * 100.0, 2)
                task_a_ver = TASK_A_MODEL_VERSION
        t_a1 = time.perf_counter()

        lbl_names = ("correct", "substitution", "deletion")
        phone_preds: list[PhonePrediction] = []
        by_word: dict[int, list[PhonePrediction]] = {}
        word_text_by_idx: dict[int, str] = {}

        for i, ((s_f, e_f), (w_idx, w_str)) in enumerate(zip(spans, word_refs)):
            probs_row = ens_pb1[i].tolist()
            raw_lbl = lbl_names[int(ens_pb1[i].argmax().item())]
            err_prob = 1.0 - float(probs_row[0])
            gated_lbl = raw_lbl if (raw_lbl != "correct" and err_prob >= gate) else "correct"
            alt_phone = self._id_to_token.get(top_alt_ids[i]) if gated_lbl == "substitution" else None
            pred = PhonePrediction(
                index=i,
                canonical_phone=phones[i],
                word=w_str,
                word_index=w_idx,
                start_sec=round(s_f * FRAME_STRIDE_SEC, 3),
                end_sec=round((e_f + 1) * FRAME_STRIDE_SEC, 3),
                raw_label=raw_lbl,
                gated_label=gated_lbl,
                error_prob=round(err_prob, 4),
                prob_correct=round(float(probs_row[0]), 4),
                prob_substitution=round(float(probs_row[1]), 4),
                prob_deletion=round(float(probs_row[2]), 4),
                top_alternative_phone=alt_phone,
            )
            phone_preds.append(pred)
            by_word.setdefault(w_idx, []).append(pred)
            word_text_by_idx[w_idx] = w_str

        boundary_preds = [
            BoundaryPrediction(
                boundary_index=k,
                addition_prob=round(float(ens_pb2[k].item()), 4),
                is_addition=bool(
                    float(ens_pb2[k].item()) >= self._ensemble_b2_threshold
                    and float(ens_pb2[k].item()) >= gate
                ),
            )
            for k in range(len(phone_ids) + 1)
        ]

        word_summaries = []
        for w_idx in sorted(by_word.keys()):
            w_preds = by_word[w_idx]
            err_cnt = sum(1 for p in w_preds if p.gated_label != "correct")
            word_summaries.append(
                WordPronunciationSummary(
                    word_index=w_idx,
                    word=word_text_by_idx[w_idx],
                    canonical_phones=[p.canonical_phone for p in w_preds],
                    error_count=err_cnt,
                    has_error=err_cnt > 0,
                    max_error_prob=max(p.error_prob for p in w_preds),
                    mean_error_prob=round(sum(p.error_prob for p in w_preds) / len(w_preds), 4),
                    phones=w_preds,
                )
            )

        t_end = time.perf_counter()
        return PronunciationInferenceResult(
            status="SCORED",
            transcript=transcript,
            duration_sec=round(duration_sec, 3),
            num_frames=T,
            min_error_prob=gate,
            ensemble_b2_threshold=round(self._ensemble_b2_threshold, 4),
            phones=phone_preds,
            boundaries=boundary_preds,
            words=word_summaries,
            timings_ms={
                "ctc_ms": round((t_ctc1 - t_ctc0) * 1000.0, 2),
                "align_and_features_ms": round((t_align1 - t_align0) * 1000.0, 2),
                "bilstm_ensemble_ms": round((t_bi1 - t_bi0) * 1000.0, 2),
                "task_a_ensemble_ms": round((t_a1 - t_a0) * 1000.0, 2),
                "total_ms": round((t_end - t0) * 1000.0, 2),
            },
            task_a_accuracy_score=task_a_acc,
            task_a_prosodic_score=task_a_pros,
            task_a_total_score=task_a_tot,
            task_a_model_version=task_a_ver,
        )
