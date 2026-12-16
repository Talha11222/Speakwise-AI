"""
Isolated Pronunciation Dataset Audit Script (Mission 3.6).

Performs streaming, memory-efficient audio and annotation audits for:
  - Dataset A: SpeechOcean762 (OpenSLR 101, CC BY 4.0)
  - Dataset B: L2-ARCTIC (PSI Lab, Texas A&M, CC BY-NC 4.0)

Generates machine-readable JSON summaries under `pronunciation_research/audit/`.
Strictly isolated inside `pronunciation_research/`; never modifies original
archives, audio files, or any SpeakWise backend/Android files.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import struct
import sys
from typing import Any, Optional
import wave

RESEARCH_ROOT = Path(__file__).resolve().parent.parent
SPEECHOCEAN_ROOT = RESEARCH_ROOT / "datasets" / "speechocean762"
L2_ARCTIC_ROOT = RESEARCH_ROOT / "datasets" / "l2_arctic"
AUDIT_DIR = RESEARCH_ROOT / "audit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return round(float(sorted_vals[idx]), 4)


def audit_wav_files(wav_paths: list[Path], *, base_dir: Path) -> dict[str, Any]:
    """
    Streams each WAV file individually without loading the corpus into RAM.
    Checks header metadata, duration, silence, clipping, corruption, and exact duplicates.
    """
    total = len(wav_paths)
    readable = 0
    corrupted: list[dict[str, str]] = []
    sample_rates: Counter[int] = Counter()
    channels_dist: Counter[int] = Counter()
    bit_depths: Counter[int] = Counter()
    extensions: Counter[str] = Counter()
    durations: list[float] = []
    silent_files: list[dict[str, Any]] = []
    clipped_files: list[dict[str, Any]] = []
    audio_hashes: dict[str, list[str]] = defaultdict(list)
    representative_checks: list[dict[str, Any]] = []

    sample_indices = set()
    if total > 0:
        step = max(1, total // 5)
        sample_indices = {min(total - 1, i * step) for i in range(5)}

    for idx, wav_path in enumerate(wav_paths):
        rel = str(wav_path.relative_to(base_dir)).replace("\\", "/")
        extensions[wav_path.suffix.lower()] += 1
        try:
            with wave.open(str(wav_path), "rb") as wf:
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                nframes = wf.getnframes()

                if sr <= 0 or ch <= 0 or sw <= 0:
                    raise ValueError(f"Invalid WAV params sr={sr} ch={ch} sw={sw}")

                dur = nframes / float(sr)
                sample_rates[sr] += 1
                channels_dist[ch] += 1
                bit_depths[sw * 8] += 1
                durations.append(dur)

                # Stream frames in chunks for RMS, peak, clipping, and MD5 duplicate check
                sum_sq = 0.0
                total_samples = 0
                clipped_samples = 0
                max_abs = 0
                h_md5 = hashlib.md5()
                max_int = (1 << (sw * 8 - 1)) - 1
                min_int = -(1 << (sw * 8 - 1))

                chunk_frames = 16384
                while True:
                    raw = wf.readframes(chunk_frames)
                    if not raw:
                        break
                    h_md5.update(raw)
                    if sw == 2:
                        count = len(raw) // 2
                        samples = struct.unpack(f"<{count}h", raw)
                        total_samples += count
                        for s in samples:
                            a = -s if s < 0 else s
                            if a > max_abs:
                                max_abs = a
                            if s >= max_int or s <= min_int:
                                clipped_samples += 1
                            sum_sq += s * s
                    elif sw == 1:
                        total_samples += len(raw)
                        for b in raw:
                            s = b - 128
                            a = -s if s < 0 else s
                            if a > max_abs:
                                max_abs = a
                            if a >= 127:
                                clipped_samples += 1
                            sum_sq += s * s

                audio_hashes[h_md5.hexdigest()].append(rel)
                readable += 1

                if total_samples > 0 and max_int > 0:
                    rms_norm = math.sqrt(sum_sq / total_samples) / float(max_int)
                    peak_norm = max_abs / float(max_int)
                    rms_db = round(20.0 * math.log10(max(rms_norm, 1e-12)), 2)
                    clip_ratio = clipped_samples / float(total_samples)
                else:
                    rms_db = -120.0
                    peak_norm = 0.0
                    clip_ratio = 0.0

                if rms_db < -50.0 or peak_norm < 0.005:
                    silent_files.append(
                        {"file": rel, "duration_sec": round(dur, 3), "rms_db": rms_db, "peak": round(peak_norm, 5)}
                    )
                if clip_ratio >= 0.001:
                    clipped_files.append(
                        {"file": rel, "duration_sec": round(dur, 3), "clip_ratio": round(clip_ratio, 6)}
                    )

                if idx in sample_indices:
                    representative_checks.append(
                        {
                            "file": rel,
                            "sample_rate_hz": sr,
                            "channels": ch,
                            "bits_per_sample": sw * 8,
                            "duration_sec": round(dur, 3),
                            "rms_db": rms_db,
                            "peak_norm": round(peak_norm, 4),
                            "clip_ratio": round(clip_ratio, 6),
                        }
                    )
        except Exception as exc:
            corrupted.append({"file": rel, "error": f"{type(exc).__name__}: {exc}"})

    durations_sorted = sorted(durations)
    total_dur_sec = sum(durations)
    duplicate_groups = [files for files in audio_hashes.values() if len(files) > 1]

    return {
        "total_audio_files": total,
        "readable_files": readable,
        "corrupted_files_count": len(corrupted),
        "corrupted_files_sample": corrupted[:20],
        "format_distribution": dict(extensions),
        "sample_rate_distribution_hz": {str(k): v for k, v in sorted(sample_rates.items())},
        "channel_distribution": {str(k): v for k, v in sorted(channels_dist.items())},
        "bit_depth_distribution": {str(k): v for k, v in sorted(bit_depths.items())},
        "duration_sec": {
            "min": round(durations_sorted[0], 4) if durations_sorted else 0.0,
            "max": round(durations_sorted[-1], 4) if durations_sorted else 0.0,
            "mean": round(statistics.mean(durations_sorted), 4) if durations_sorted else 0.0,
            "median": round(statistics.median(durations_sorted), 4) if durations_sorted else 0.0,
            "p95": _percentile(durations_sorted, 95),
            "total_sec": round(total_dur_sec, 2),
            "total_hours": round(total_dur_sec / 3600.0, 3),
        },
        "silent_or_near_silent_count": len(silent_files),
        "silent_or_near_silent_sample": silent_files[:15],
        "clipping_files_count": len(clipped_files),
        "clipping_files_sample": clipped_files[:15],
        "duplicate_audio_groups_count": len(duplicate_groups),
        "duplicate_audio_groups_sample": duplicate_groups[:10],
        "representative_audio_checks": representative_checks,
    }


def _summarize_numeric(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "histogram": {}}
    hist = Counter(values)
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "histogram": {str(k): hist[k] for k in sorted(hist.keys())},
    }


def _read_kaldi_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not path.exists():
        return mapping
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                mapping[parts[0]] = parts[1]
    return mapping


def audit_speechocean762() -> dict[str, Any]:
    original_dir = SPEECHOCEAN_ROOT / "original"
    extracted_dir = SPEECHOCEAN_ROOT / "extracted"
    archives = sorted(original_dir.glob("*.tar.gz")) + sorted(original_dir.glob("*.zip"))

    archive_info: Optional[dict[str, Any]] = None
    if archives:
        arch = archives[0]
        archive_info = {
            "filename": arch.name,
            "size_bytes": arch.stat().st_size,
            "size_mb": round(arch.stat().st_size / 1048576.0, 2),
            "sha256": sha256_file(arch),
        }

    # Locate root inside extracted/ (typically extracted/speechocean762/)
    dataset_root = extracted_dir / "speechocean762"
    if not dataset_root.exists():
        candidates = [p for p in extracted_dir.iterdir() if p.is_dir()] if extracted_dir.exists() else []
        dataset_root = candidates[0] if candidates else extracted_dir

    scores_path = dataset_root / "resource" / "scores.json"
    if not scores_path.exists():
        return {
            "dataset": "speechocean762",
            "acquired": False,
            "archive": archive_info,
            "error": f"Expected resource/scores.json not found under {dataset_root}",
        }

    # Top-level directory tree snapshot
    top_entries = sorted(
        [
            {"name": p.name, "type": "dir" if p.is_dir() else "file"}
            for p in dataset_root.iterdir()
        ],
        key=lambda x: x["name"],
    )
    resource_files = sorted([p.name for p in (dataset_root / "resource").iterdir() if p.is_file()])

    # Official Kaldi split files
    train_wav_scp = _read_kaldi_map(dataset_root / "train" / "wav.scp")
    test_wav_scp = _read_kaldi_map(dataset_root / "test" / "wav.scp")
    train_utt2spk = _read_kaldi_map(dataset_root / "train" / "utt2spk")
    test_utt2spk = _read_kaldi_map(dataset_root / "test" / "utt2spk")
    spk2age = {
        **_read_kaldi_map(dataset_root / "train" / "spk2age"),
        **_read_kaldi_map(dataset_root / "test" / "spk2age"),
    }
    spk2gender = {
        **_read_kaldi_map(dataset_root / "train" / "spk2gender"),
        **_read_kaldi_map(dataset_root / "test" / "spk2gender"),
    }

    # Audio audit
    wav_paths = sorted(dataset_root.rglob("*.WAV")) + sorted(dataset_root.rglob("*.wav"))
    # Deduplicate case-insensitively on Windows
    seen_lower: set[str] = set()
    unique_wavs: list[Path] = []
    for p in wav_paths:
        key = str(p).lower()
        if key not in seen_lower:
            seen_lower.add(key)
            unique_wavs.append(p)
    audio_stats = audit_wav_files(unique_wavs, base_dir=dataset_root)

    # Check missing WAVs referenced in wav.scp
    missing_train_wavs = [
        utt for utt, rel in train_wav_scp.items() if not (dataset_root / rel).exists()
    ]
    missing_test_wavs = [
        utt for utt, rel in test_wav_scp.items() if not (dataset_root / rel).exists()
    ]

    # Parse scores.json
    with scores_path.open("r", encoding="utf-8") as fh:
        scores_data: dict[str, Any] = json.load(fh)

    scores_detail_path = dataset_root / "resource" / "scores-detail.json"
    has_scores_detail = scores_detail_path.exists()
    annotator_count_sample = None
    if has_scores_detail:
        with scores_detail_path.open("r", encoding="utf-8") as fh:
            detail_obj = json.load(fh)
        first_detail = next(iter(detail_obj.values()), None)
        if isinstance(first_detail, dict) and isinstance(first_detail.get("accuracy"), list):
            annotator_count_sample = len(first_detail["accuracy"])

    sent_fields = ("accuracy", "completeness", "fluency", "prosodic", "total")
    sent_vals: dict[str, list[float]] = {k: [] for k in sent_fields}
    sent_missing: Counter[str] = Counter()
    sent_invalid: Counter[str] = Counter()

    word_fields = ("accuracy", "stress", "total")
    word_vals: dict[str, list[float]] = {k: [] for k in word_fields}
    word_missing: Counter[str] = Counter()
    word_invalid: Counter[str] = Counter()

    phone_acc_vals: list[float] = []
    phone_inventory: Counter[str] = Counter()
    mispron_count = 0
    total_words = 0
    total_phones = 0
    phone_len_mismatches = 0

    representative_examples: list[dict[str, Any]] = []
    all_utt_ids = sorted(scores_data.keys())
    rep_indices = {0, len(all_utt_ids) // 5, (2 * len(all_utt_ids)) // 5, (3 * len(all_utt_ids)) // 5, (4 * len(all_utt_ids)) // 5}

    for idx, utt_id in enumerate(all_utt_ids):
        rec = scores_data[utt_id]
        for f in sent_fields:
            v = rec.get(f)
            if v is None:
                sent_missing[f] += 1
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                sent_vals[f].append(float(v))
            else:
                sent_invalid[f] += 1

        words_list = rec.get("words") or []
        total_words += len(words_list)
        for w in words_list:
            for wf in word_fields:
                wv = w.get(wf)
                if wv is None:
                    word_missing[wf] += 1
                elif isinstance(wv, (int, float)) and not isinstance(wv, bool):
                    word_vals[wf].append(float(wv))
                else:
                    word_invalid[wf] += 1

            phones = w.get("phones") or []
            p_accs = w.get("phones-accuracy") or []
            if len(phones) != len(p_accs):
                phone_len_mismatches += 1
            for ph in phones:
                phone_inventory[str(ph)] += 1
            for pa in p_accs:
                if isinstance(pa, (int, float)) and not isinstance(pa, bool):
                    phone_acc_vals.append(float(pa))
            total_phones += len(phones)
            misprons = w.get("mispronunciations") or []
            mispron_count += len(misprons)

        if idx in rep_indices:
            split_label = "train" if utt_id in train_wav_scp else ("test" if utt_id in test_wav_scp else "unknown")
            audio_rel = train_wav_scp.get(utt_id) or test_wav_scp.get(utt_id)
            spk_id = train_utt2spk.get(utt_id) or test_utt2spk.get(utt_id)
            representative_examples.append(
                {
                    "utterance_id": utt_id,
                    "split": split_label,
                    "speaker_id": spk_id,
                    "speaker_age": spk2age.get(spk_id) if spk_id else None,
                    "speaker_gender": spk2gender.get(spk_id) if spk_id else None,
                    "audio_file": audio_rel,
                    "text": rec.get("text"),
                    "sentence_scores": {f: rec.get(f) for f in sent_fields},
                    "words_sample": (rec.get("words") or [])[:4],
                }
            )

    # Speaker leakage & demographic analysis
    train_speakers = sorted(set(train_utt2spk.values()))
    test_speakers = sorted(set(test_utt2spk.values()))
    speaker_overlap = sorted(set(train_speakers) & set(test_speakers))

    def _age_group(spk: str) -> str:
        raw = spk2age.get(spk)
        if raw is None:
            return "unknown"
        try:
            return "child" if int(raw) < 18 else "adult"
        except ValueError:
            return "unknown"

    train_age_groups = Counter(_age_group(s) for s in train_speakers)
    test_age_groups = Counter(_age_group(s) for s in test_speakers)
    train_genders = Counter(spk2gender.get(s, "unknown") for s in train_speakers)
    test_genders = Counter(spk2gender.get(s, "unknown") for s in test_speakers)

    # Propose deterministic speaker-independent validation split (~16% of train speakers = 20 speakers,
    # stratified by age_group + gender, leaving official test set 100% untouched)
    rng = random.Random(42)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for spk in train_speakers:
        strata[(_age_group(spk), spk2gender.get(spk, "unknown"))].append(spk)
    proposed_val_speakers: list[str] = []
    proposed_train_speakers: list[str] = []
    for key in sorted(strata.keys()):
        bucket = sorted(strata[key])
        rng.shuffle(bucket)
        n_val = max(1, round(len(bucket) * 0.16))
        proposed_val_speakers.extend(bucket[:n_val])
        proposed_train_speakers.extend(bucket[n_val:])
    proposed_val_speakers.sort()
    proposed_train_speakers.sort()

    train_spk_utt_counts = Counter(train_utt2spk.values())
    val_utt_count = sum(train_spk_utt_counts[s] for s in proposed_val_speakers)
    trn_utt_count = sum(train_spk_utt_counts[s] for s in proposed_train_speakers)

    # Check whether phoneme timing files exist anywhere in extracted tree
    timing_files = [
        str(p.relative_to(dataset_root)).replace("\\", "/")
        for p in dataset_root.rglob("*")
        if p.is_file() and (p.suffix.lower() in (".textgrid", ".ctm", ".ali") or "align" in p.name.lower())
    ]

    return {
        "dataset": "speechocean762",
        "acquired": True,
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": archive_info,
        "directory_structure": {
            "top_level": top_entries,
            "resource_files": resource_files,
            "phoneme_timing_files_found": timing_files,
        },
        "audio_audit": audio_stats,
        "missing_wavs_referenced_in_scp": {
            "train": len(missing_train_wavs),
            "test": len(missing_test_wavs),
        },
        "annotation_audit": {
            "scores_json_utterances": len(scores_data),
            "has_scores_detail_json": has_scores_detail,
            "annotators_per_utterance_observed": annotator_count_sample,
            "total_words": total_words,
            "total_phoneme_instances": total_phones,
            "unique_phoneme_symbols_count": len(phone_inventory),
            "unique_phoneme_symbols": sorted(phone_inventory.keys()),
            "phone_length_mismatches": phone_len_mismatches,
            "mispronunciation_entries_count": mispron_count,
            "sentence_score_distributions": {f: _summarize_numeric(sent_vals[f]) for f in sent_fields},
            "sentence_missing_counts": dict(sent_missing),
            "sentence_invalid_counts": dict(sent_invalid),
            "word_score_distributions": {f: _summarize_numeric(word_vals[f]) for f in word_fields},
            "word_missing_counts": dict(word_missing),
            "word_invalid_counts": dict(word_invalid),
            "phoneme_accuracy_distribution": _summarize_numeric(phone_acc_vals),
            "task_example_counts": {
                "sentence_pronunciation_quality": len(sent_vals["total"]),
                "word_pronunciation_accuracy": len(word_vals["accuracy"]),
                "word_stress_assessment": len(word_vals["stress"]),
                "phoneme_pronunciation_quality": len(phone_acc_vals),
            },
        },
        "speaker_and_split_audit": {
            "official_train_utterances": len(train_wav_scp),
            "official_test_utterances": len(test_wav_scp),
            "official_train_speakers_count": len(train_speakers),
            "official_test_speakers_count": len(test_speakers),
            "speaker_overlap_count": len(speaker_overlap),
            "speaker_overlap_ids": speaker_overlap,
            "train_age_groups": dict(train_age_groups),
            "test_age_groups": dict(test_age_groups),
            "train_genders": dict(train_genders),
            "test_genders": dict(test_genders),
            "proposed_split_preserving_official_test": {
                "train_speakers_count": len(proposed_train_speakers),
                "train_utterances_count": trn_utt_count,
                "val_speakers_count": len(proposed_val_speakers),
                "val_utterances_count": val_utt_count,
                "val_speaker_ids": proposed_val_speakers,
                "test_speakers_count": len(test_speakers),
                "test_utterances_count": len(test_wav_scp),
            },
        },
        "representative_examples": representative_examples,
    }


def _parse_praat_textgrid_tier(tg_path: Path, target_tier: str = "phones") -> list[tuple[float, float, str]]:
    """Minimal dependency-free Praat TextGrid interval parser for L2-ARCTIC."""
    text = tg_path.read_text(encoding="utf-8", errors="replace")
    tier_blocks = re.split(r"item \[\d+\]:", text)
    for block in tier_blocks[1:]:
        m_name = re.search(r'name\s*=\s*"([^"]+)"', block)
        if not m_name or m_name.group(1).strip().lower() != target_tier.lower():
            continue
        intervals: list[tuple[float, float, str]] = []
        for m in re.finditer(
            r'xmin\s*=\s*([0-9.eE+-]+)\s*xmax\s*=\s*([0-9.eE+-]+)\s*text\s*=\s*"([^"]*)"',
            block,
        ):
            intervals.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
        return intervals
    return []


def audit_l2_arctic() -> dict[str, Any]:
    extracted_dir = L2_ARCTIC_ROOT / "extracted"
    speaker_dirs = (
        sorted([p for p in extracted_dir.rglob("*") if p.is_dir() and (p / "wav").is_dir()])
        if extracted_dir.exists()
        else []
    )
    if not speaker_dirs:
        return {
            "dataset": "l2_arctic",
            "acquired": False,
            "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "reason": (
                "Official L2-ARCTIC download at https://psi.engr.tamu.edu/l2-arctic-corpus/ "
                "requires user Name, Email, Affiliation, and reCAPTCHA verification; automated "
                "email delivers the official Google Drive download link. Per strict access & "
                "licensing rules, no CAPTCHA bypass or unofficial mirror was used."
            ),
            "official_access_steps": [
                "Open https://psi.engr.tamu.edu/l2-arctic-corpus/ in a browser.",
                "Review the CC BY-NC 4.0 licence terms.",
                "Submit Name, Email, Affiliation and complete reCAPTCHA.",
                "Download the official archive from the link emailed by Texas A&M PSI Lab.",
                "Place the original archive in pronunciation_research/datasets/l2_arctic/original/ and extract into pronunciation_research/datasets/l2_arctic/extracted/.",
                "Re-run pronunciation_research/scripts/audit_datasets.py to populate full L2-ARCTIC statistics.",
            ],
        }

    # Full L2-ARCTIC audit when extracted speaker directories are present
    wav_paths = sorted(p for d in speaker_dirs for p in (d / "wav").glob("*.wav"))
    audio_stats = audit_wav_files(wav_paths, base_dir=extracted_dir)

    sub_count = del_count = add_count = correct_count = 0
    invalid_align = 0
    annotated_utts = 0
    err_by_phone: Counter[str] = Counter()
    err_by_spk: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []

    for spk_dir in speaker_dirs:
        spk = spk_dir.name
        ann_dir = spk_dir / "annotation"
        if not ann_dir.is_dir():
            continue
        for tg in sorted(ann_dir.glob("*.TextGrid")):
            annotated_utts += 1
            intervals = _parse_praat_textgrid_tier(tg, "phones")
            for xmin, xmax, label in intervals:
                if xmax < xmin:
                    invalid_align += 1
                    continue
                if not label or label.lower() in ("sil", "sp", "spn", ""):
                    continue
                if "," in label:
                    parts = [p.strip() for p in label.split(",")]
                    if len(parts) >= 3:
                        cpl, ppl, etype = parts[0], parts[1], parts[2].lower()
                        if etype.startswith("s"):
                            sub_count += 1
                            err_by_phone[cpl] += 1
                            err_by_spk[spk] += 1
                        elif etype.startswith("d"):
                            del_count += 1
                            err_by_phone[cpl] += 1
                            err_by_spk[spk] += 1
                        elif etype.startswith("a"):
                            add_count += 1
                            err_by_phone[ppl] += 1
                            err_by_spk[spk] += 1
                        if len(examples) < 12:
                            examples.append(
                                {
                                    "audio": f"{spk}/wav/{tg.stem}.wav",
                                    "expected_phoneme": cpl,
                                    "perceived_phoneme": ppl,
                                    "error_type": etype,
                                    "start_time": round(xmin, 4),
                                    "end_time": round(xmax, 4),
                                }
                            )
                else:
                    correct_count += 1

    return {
        "dataset": "l2_arctic",
        "acquired": True,
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "speaker_count": len(speaker_dirs),
        "speakers": [d.name for d in speaker_dirs],
        "audio_audit": audio_stats,
        "annotation_audit": {
            "annotated_utterances": annotated_utts,
            "substitutions": sub_count,
            "deletions": del_count,
            "additions": add_count,
            "correctly_produced_phonemes": correct_count,
            "invalid_alignments": invalid_align,
            "top_error_phonemes": dict(err_by_phone.most_common(20)),
            "errors_by_speaker": dict(sorted(err_by_spk.items())),
        },
        "representative_examples": examples,
    }


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    so_report = audit_speechocean762()
    l2_report = audit_l2_arctic()

    so_out = AUDIT_DIR / "speechocean762_audit.json"
    l2_out = AUDIT_DIR / "l2_arctic_audit.json"
    so_out.write_text(json.dumps(so_report, indent=2, ensure_ascii=False), encoding="utf-8")
    l2_out.write_text(json.dumps(l2_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        json.dumps(
            {
                "speechocean762_acquired": so_report.get("acquired"),
                "speechocean762_audit_json": str(so_out),
                "l2_arctic_acquired": l2_report.get("acquired"),
                "l2_arctic_audit_json": str(l2_out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
