#!/usr/bin/env python3
"""Extract frozen Stage 2 CTC-GOP features and phoneme-pooled embeddings for Task A (SpeechOcean762).

Usable both locally on CPU (with `--max-utterances 5` for smoke testing) and on Colab GPU
for full 5,000-utterance extraction. Strictly excludes `completeness` and `fluency`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Optional
import wave

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2ForCTC

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFESTS_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "speechocean762" / "processed"
DEFAULT_AUDIO_ROOT = REPO_ROOT / "pronunciation_research" / "datasets" / "speechocean762" / "extracted" / "speechocean762"
DEFAULT_CKPT_DIR = REPO_ROOT / "pronunciation_research" / "checkpoints" / "best_ctc_foundation"
DEFAULT_OUTPUT_DIR = DEFAULT_MANIFESTS_DIR / "cached_features"

PHONE_ID_START = 3
PHONE_ID_END = 42  # exclusive (IDs 3..41)
TARGET_SAMPLE_RATE = 16000
FRAME_STRIDE_SEC = 0.020

GOP_FEATURE_NAMES = [
    "canonical_mean_log_prob",
    "max_nonblank_log_prob",
    "gop_max",
    "gop_margin",
    "mean_frame_entropy",
    "mean_blank_prob",
    "dur_frames",
    "dur_sec",
    "rel_start_pos",
    "rel_end_pos",
    "canonical_phone_id",
    "stress_digit_flag",
]


def atomic_save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_torch(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_16khz_mono_wav(wav_path: Path) -> torch.Tensor:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit in {wav_path}")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm[: (len(pcm) // ch) * ch].reshape(-1, ch).mean(axis=1)
    if sr != TARGET_SAMPLE_RATE and len(pcm) > 1:
        new_len = max(1, int(round(len(pcm) * TARGET_SAMPLE_RATE / float(sr))))
        pcm = np.interp(
            np.linspace(0.0, len(pcm) - 1, num=new_len),
            np.linspace(0.0, len(pcm) - 1, num=len(pcm)),
            pcm,
        ).astype(np.float32)
    mean = float(pcm.mean())
    std = float(np.sqrt(pcm.var() + 1e-7))
    return torch.from_numpy((pcm - mean) / std)


def viterbi_ctc_forced_align(
    log_probs: np.ndarray,
    target_ids: list[int],
    blank_id: int = 0,
) -> Optional[list[tuple[int, int]]]:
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
        frames = np.where(path == (2 * i + 1))[0]
        if len(frames) == 0:
            return None
        spans.append((int(frames[0]), int(frames[-1])))
    return spans


def uniform_fallback_spans(T: int, L: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, max(T - 1, 0), num=L + 1).round().astype(int)
    spans = []
    for i in range(L):
        s = min(int(edges[i]), max(T - 1, 0))
        e = max(s, min(int(edges[i + 1]), max(T - 1, 0)))
        spans.append((s, e))
    return spans


def extract_utterance_record(
    rec: dict,
    audio_root: Path,
    model: Wav2Vec2ForCTC,
    device: torch.device,
) -> dict:
    wav = load_16khz_mono_wav(audio_root / rec["audio_relpath"]).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(wav, output_hidden_states=True)
        log_probs = F.log_softmax(out.logits[0], dim=-1).cpu()
        hidden = out.hidden_states[-1][0].cpu()

    T = int(log_probs.shape[0])
    phone_ids: list[int] = []
    stress_flags: list[float] = []
    word_indices: list[int] = []
    phone_acc_raw: list[float] = []
    phone_acc_norm: list[float] = []
    word_targets: list[dict] = []

    for w_idx, w in enumerate(rec["words"]):
        word_targets.append({
            "text": w["text"],
            "accuracy": float(w["accuracy"]),
            "accuracy_norm": float(w["accuracy_norm"]),
            "stress": int(w["stress"]),
        })
        for cid, st, pa_r, pa_n in zip(
            w["canonical_phone_ids"],
            w["stress_digits"],
            w["phones_accuracy"],
            w["phones_accuracy_norm"],
        ):
            phone_ids.append(int(cid))
            stress_flags.append(-1.0 if st is None else float(st))
            word_indices.append(w_idx)
            phone_acc_raw.append(float(pa_r))
            phone_acc_norm.append(float(pa_n))

    L = len(phone_ids)
    spans = viterbi_ctc_forced_align(log_probs.numpy(), phone_ids, blank_id=0)
    alignment_ok = spans is not None
    if spans is None:
        spans = uniform_fallback_spans(T, L)

    probs = log_probs.exp()
    frame_entropy = -(probs * log_probs).sum(dim=-1)
    phone_lp = log_probs[:, PHONE_ID_START:PHONE_ID_END]
    max_all_phone_lp, _ = phone_lp.max(dim=-1)
    blank_probs = probs[:, 0]

    gop_features = torch.zeros((L, len(GOP_FEATURE_NAMES)), dtype=torch.float32)
    phone_embeddings = torch.zeros((L, int(hidden.shape[-1])), dtype=torch.float16)

    for i, (s, e) in enumerate(spans):
        cid = phone_ids[i]
        seg_lp_c = log_probs[s : e + 1, cid]
        seg_max_lp = max_all_phone_lp[s : e + 1]
        seg_phone_lp = phone_lp[s : e + 1].clone()
        seg_phone_lp[:, cid - PHONE_ID_START] = -1e9
        seg_comp_lp, _ = seg_phone_lp.max(dim=-1)

        dur_f = float(e - s + 1)
        gop_features[i] = torch.tensor([
            float(seg_lp_c.mean().item()),
            float(seg_max_lp.max().item()),
            float((seg_lp_c - seg_max_lp).mean().item()),
            float((seg_lp_c - seg_comp_lp).mean().item()),
            float(frame_entropy[s : e + 1].mean().item()),
            float(blank_probs[s : e + 1].mean().item()),
            dur_f,
            dur_f * FRAME_STRIDE_SEC,
            float(s) / float(max(T, 1)),
            float(e + 1) / float(max(T, 1)),
            float(cid),
            stress_flags[i],
        ], dtype=torch.float32)

        phone_embeddings[i] = hidden[s : e + 1].mean(dim=0).to(torch.float16)

    p_raw_t = torch.tensor(phone_acc_raw, dtype=torch.float32)
    p_norm_t = torch.tensor(phone_acc_norm, dtype=torch.float32)
    w_idx_t = torch.tensor(word_indices, dtype=torch.long)

    assert torch.isfinite(gop_features).all(), f"Non-finite GOP in {rec['utterance_id']}"
    assert torch.isfinite(phone_embeddings).all(), f"Non-finite emb in {rec['utterance_id']}"
    assert torch.isfinite(p_raw_t).all() and torch.isfinite(p_norm_t).all()

    return {
        "utterance_id": rec["utterance_id"],
        "speaker_id": rec["speaker_id"],
        "age": rec["age"],
        "age_group": rec["age_group"],
        "gender": rec["gender"],
        "num_frames": T,
        "alignment_ok": alignment_ok,
        "gop_features": gop_features,
        "phone_embeddings": phone_embeddings,
        "word_indices": w_idx_t,
        "canonical_phone_ids": torch.tensor(phone_ids, dtype=torch.long),
        "phone_targets_raw": p_raw_t,
        "phone_targets_norm": p_norm_t,
        "word_targets": word_targets,
        "sentence_targets": dict(rec["sentence_targets"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Task A SpeechOcean762 CTC features.")
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_MANIFESTS_DIR)
    parser.add_argument("--audio-root", type=Path, default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--splits", type=str, default="train_105,val_20,official_test_125")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-utterances", type=int, default=None)
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    model = Wav2Vec2ForCTC.from_pretrained(str(args.checkpoint_dir), local_files_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    report = {
        "device": str(device),
        "gop_feature_names": GOP_FEATURE_NAMES,
        "gop_feature_dim": len(GOP_FEATURE_NAMES),
        "embedding_dim": 768,
        "splits": {},
    }

    for split_name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        manifest_path = args.manifests_dir / f"{split_name}.jsonl"
        lines = [l for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.max_utterances is not None:
            lines = lines[: args.max_utterances]

        t0 = time.perf_counter()
        records = []
        fallback_count = 0
        total_phones = 0

        for idx, line in enumerate(lines, start=1):
            rec = json.loads(line)
            feat_rec = extract_utterance_record(rec, args.audio_root, model, device)
            if not feat_rec["alignment_ok"]:
                fallback_count += 1
            total_phones += int(feat_rec["gop_features"].shape[0])
            records.append(feat_rec)
            if idx % 250 == 0:
                print(f"[{split_name}] {idx}/{len(lines)} extracted ({time.perf_counter() - t0:.1f}s)")

        out_pt = args.output_dir / f"{split_name}_features.pt"
        atomic_save_torch({
            "split": split_name,
            "gop_feature_names": GOP_FEATURE_NAMES,
            "records": records,
        }, out_pt)
        elapsed = round(time.perf_counter() - t0, 2)
        report["splits"][split_name] = {
            "utterances": len(records),
            "phones": total_phones,
            "alignment_ok_count": len(records) - fallback_count,
            "alignment_fallback_count": fallback_count,
            "alignment_success_rate": round((len(records) - fallback_count) / max(len(records), 1), 6),
            "cache_file": str(out_pt),
            "cache_size_bytes": out_pt.stat().st_size,
            "elapsed_sec": elapsed,
        }
        print(f"[{split_name}] Saved {len(records)} utts ({total_phones} phones, fallbacks={fallback_count}) -> {out_pt} ({elapsed}s)")

    atomic_save_json(report, args.output_dir / "feature_extraction_report.json")


if __name__ == "__main__":
    main()
