#!/usr/bin/env python3
"""Prepare reproducible SpeechOcean762 Task A splits and normalized manifests.

Implements the approved Mission 3.6 Task A methodology:
- Stratifies the 125 official training speakers into `train_105` (105 speakers)
  and `val_20` (20 speakers) jointly by (age_group x gender x speaker-mean total
  score quartile), without ever using `official_test_125` for split selection.
- Keeps `official_test_125` (125 official test speakers, 2,500 utterances) locked.
- Extracts sentence targets (`accuracy`, `prosodic`, `total`, raw & [0, 1] normalized),
  word targets (`accuracy`, `stress`), and phoneme targets (`phones-accuracy`).
- Explicitly excludes `completeness` and `fluency` from training target fields.
- Validates every phoneme against `best_ctc_foundation/vocab.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import wave

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_ROOT = (
    REPO_ROOT
    / "pronunciation_research"
    / "datasets"
    / "speechocean762"
    / "extracted"
    / "speechocean762"
)
PROCESSED_DIR = (
    REPO_ROOT / "pronunciation_research" / "datasets" / "speechocean762" / "processed"
)
VOCAB_PATH = (
    REPO_ROOT
    / "pronunciation_research"
    / "checkpoints"
    / "best_ctc_foundation"
    / "vocab.json"
)

STRESS_RE = re.compile(r"([012])$")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_kv_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            out[parts[0]] = parts[1].strip()
    return out


def strip_stress(phone: str) -> tuple[str, int | None]:
    m = STRESS_RE.search(phone.strip())
    if m:
        return STRESS_RE.sub("", phone.strip()), int(m.group(1))
    return phone.strip(), None


def read_wav_duration_sec(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.getnframes()
        return round(float(frames) / float(sr), 4) if sr > 0 else 0.0


def parse_official_split(
    split_dir_name: str,
    scores: dict,
    vocab: dict[str, int],
    oov_counter: Counter,
) -> tuple[list[dict], dict[str, dict]]:
    split_dir = EXTRACTED_ROOT / split_dir_name
    wav_scp = load_kv_map(split_dir / "wav.scp")
    utt2spk = load_kv_map(split_dir / "utt2spk")
    spk2age = load_kv_map(split_dir / "spk2age")
    spk2gender = load_kv_map(split_dir / "spk2gender")

    records: list[dict] = []
    spk_stats: dict[str, dict] = defaultdict(lambda: {"totals": [], "phones": 0, "lt2": 0})

    for utt_id in sorted(wav_scp.keys()):
        rel_wav = wav_scp[utt_id].replace("\\", "/")
        wav_path = EXTRACTED_ROOT / rel_wav
        if not wav_path.exists():
            raise FileNotFoundError(f"Missing audio file: {wav_path}")

        spk_id = utt2spk[utt_id]
        age = int(spk2age[spk_id])
        gender = spk2gender[spk_id].lower()
        age_group = "child" if age <= 16 else "adult"
        sc = scores[utt_id]

        words_out = []
        utt_phones_total = 0
        utt_phones_lt2 = 0
        for w in sc["words"]:
            raw_phones = list(w["phones"])
            p_acc = [float(x) for x in w["phones-accuracy"]]
            assert len(raw_phones) == len(p_acc), f"Phone alignment mismatch in {utt_id}"

            canon_phones = []
            canon_ids = []
            stress_digits = []
            for p, pa in zip(raw_phones, p_acc):
                cp, st = strip_stress(p)
                if cp not in vocab or vocab[cp] < 3:
                    oov_counter[p] += 1
                    cid = vocab.get("<unk>", 1)
                else:
                    cid = vocab[cp]
                canon_phones.append(cp)
                canon_ids.append(cid)
                stress_digits.append(st)
                utt_phones_total += 1
                if pa < 2.0:
                    utt_phones_lt2 += 1

            words_out.append({
                "text": w["text"],
                "accuracy": float(w["accuracy"]),
                "accuracy_norm": round(float(w["accuracy"]) / 10.0, 4),
                "stress": int(w["stress"]),
                "phones": raw_phones,
                "canonical_phones": canon_phones,
                "canonical_phone_ids": canon_ids,
                "stress_digits": stress_digits,
                "phones_accuracy": p_acc,
                "phones_accuracy_norm": [round(x / 2.0, 4) for x in p_acc],
            })

        raw_acc = float(sc["accuracy"])
        raw_pros = float(sc["prosodic"])
        raw_tot = float(sc["total"])

        rec = {
            "utterance_id": utt_id,
            "official_split": split_dir_name,
            "speaker_id": spk_id,
            "age": age,
            "age_group": age_group,
            "gender": gender,
            "audio_relpath": rel_wav,
            "duration_sec": read_wav_duration_sec(wav_path),
            "text": sc["text"],
            "sentence_targets": {
                "accuracy": raw_acc,
                "prosodic": raw_pros,
                "total": raw_tot,
                "accuracy_norm": round(raw_acc / 10.0, 4),
                "prosodic_norm": round(raw_pros / 10.0, 4),
                "total_norm": round(raw_tot / 10.0, 4),
            },
            "words": words_out,
        }
        records.append(rec)

        spk_stats[spk_id]["age"] = age
        spk_stats[spk_id]["age_group"] = age_group
        spk_stats[spk_id]["gender"] = gender
        spk_stats[spk_id]["totals"].append(raw_tot)
        spk_stats[spk_id]["phones"] += utt_phones_total
        spk_stats[spk_id]["lt2"] += utt_phones_lt2

    for spk_id, st in spk_stats.items():
        st["mean_total"] = sum(st["totals"]) / len(st["totals"])
        st["lt2_rate"] = st["lt2"] / st["phones"]

    return records, dict(spk_stats)


def stratify_train_val_speakers(
    train_spk_stats: dict[str, dict], seed: int, val_count: int = 20
) -> tuple[set[str], set[str]]:
    spks_sorted = sorted(
        train_spk_stats.keys(), key=lambda s: (train_spk_stats[s]["mean_total"], s)
    )
    n = len(spks_sorted)
    for idx, spk_id in enumerate(spks_sorted):
        train_spk_stats[spk_id]["quartile"] = min(3, (idx * 4) // n)

    strata: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    for spk_id in spks_sorted:
        st = train_spk_stats[spk_id]
        strata[(st["age_group"], st["gender"], st["quartile"])].append(spk_id)

    # Largest-remainder proportional allocation across (age_group x gender x quartile)
    raw_alloc = {k: len(v) * val_count / float(n) for k, v in strata.items()}
    alloc = {k: int(math.floor(v)) for k, v in raw_alloc.items()}
    rem = val_count - sum(alloc.values())
    for k in sorted(raw_alloc.keys(), key=lambda x: (-(raw_alloc[x] - alloc[x]), x)):
        if rem == 0:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1
            rem -= 1

    # Search seeded stratified draws using ONLY the 125 training speakers
    full_mean_tot = sum(st["mean_total"] for st in train_spk_stats.values()) / n
    full_lt2 = sum(st["lt2"] for st in train_spk_stats.values()) / sum(
        st["phones"] for st in train_spk_stats.values()
    )

    rng = random.Random(seed)
    best_val: set[str] | None = None
    best_cost = float("inf")

    for _ in range(250):
        candidate_val: set[str] = set()
        for k in sorted(strata.keys()):
            pool = list(strata[k])
            rng.shuffle(pool)
            candidate_val.update(pool[: alloc[k]])

        v_tot = sum(train_spk_stats[s]["mean_total"] for s in candidate_val) / len(candidate_val)
        v_lt2 = sum(train_spk_stats[s]["lt2"] for s in candidate_val) / sum(
            train_spk_stats[s]["phones"] for s in candidate_val
        )
        cost = abs(v_tot - full_mean_tot) + 10.0 * abs(v_lt2 - full_lt2)
        if cost < best_cost:
            best_cost = cost
            best_val = candidate_val

    assert best_val is not None and len(best_val) == val_count
    train_105 = set(train_spk_stats.keys()) - best_val
    return train_105, best_val


def summarize_split(records: list[dict]) -> dict:
    spks = sorted({r["speaker_id"] for r in records})
    child_spks = len({r["speaker_id"] for r in records if r["age_group"] == "child"})
    adult_spks = len({r["speaker_id"] for r in records if r["age_group"] == "adult"})
    male_spks = len({r["speaker_id"] for r in records if r["gender"] == "m"})
    female_spks = len({r["speaker_id"] for r in records if r["gender"] == "f"})

    accs = [r["sentence_targets"]["accuracy"] for r in records]
    pross = [r["sentence_targets"]["prosodic"] for r in records]
    tots = [r["sentence_targets"]["total"] for r in records]

    def _mean_std(xs: list[float]) -> tuple[float, float]:
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / len(xs)
        return round(m, 4), round(math.sqrt(v), 4)

    total_phones = 0
    lt2_phones = 0
    stress5_words = 0
    total_words = 0
    for r in records:
        for w in r["words"]:
            total_words += 1
            if w["stress"] == 5:
                stress5_words += 1
            for pa in w["phones_accuracy"]:
                total_phones += 1
                if pa < 2.0:
                    lt2_phones += 1

    acc_m, acc_s = _mean_std(accs)
    pros_m, pros_s = _mean_std(pross)
    tot_m, tot_s = _mean_std(tots)

    return {
        "speakers": len(spks),
        "child_speakers": child_spks,
        "adult_speakers": adult_spks,
        "male_speakers": male_spks,
        "female_speakers": female_spks,
        "utterances": len(records),
        "words": total_words,
        "stress5_words": stress5_words,
        "phones": total_phones,
        "phones_lt2_count": lt2_phones,
        "phones_lt2_rate": round(lt2_phones / float(total_phones), 6),
        "accuracy_mean": acc_m,
        "accuracy_std": acc_s,
        "prosodic_mean": pros_m,
        "prosodic_std": pros_s,
        "total_mean": tot_m,
        "total_std": tot_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SpeechOcean762 Task A splits & manifests.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    scores = json.loads((EXTRACTED_ROOT / "resource" / "scores.json").read_text(encoding="utf-8"))
    oov_counter: Counter = Counter()

    train_all_recs, train_spk_stats = parse_official_split("train", scores, vocab, oov_counter)
    test_recs, test_spk_stats = parse_official_split("test", scores, vocab, oov_counter)

    train_105_spks, val_20_spks = stratify_train_val_speakers(train_spk_stats, seed=args.seed)
    test_125_spks = set(test_spk_stats.keys())

    assert len(train_105_spks) == 105
    assert len(val_20_spks) == 20
    assert len(test_125_spks) == 125
    assert not (train_105_spks & val_20_spks)
    assert not (train_105_spks & test_125_spks)
    assert not (val_20_spks & test_125_spks)

    train_105_recs = [r for r in train_all_recs if r["speaker_id"] in train_105_spks]
    val_20_recs = [r for r in train_all_recs if r["speaker_id"] in val_20_spks]
    assert len(train_105_recs) + len(val_20_recs) + len(test_recs) == 5000

    for rec in train_105_recs:
        rec["task_a_split"] = "train_105"
    for rec in val_20_recs:
        rec["task_a_split"] = "val_20"
    for rec in test_recs:
        rec["task_a_split"] = "official_test_125"

    # Protocol balance checks
    s_tr = summarize_split(train_105_recs)
    s_va = summarize_split(val_20_recs)
    s_te = summarize_split(test_recs)

    diff_tot_tr_va = abs(s_va["total_mean"] - s_tr["total_mean"])
    diff_tot_te_va = abs(s_va["total_mean"] - s_te["total_mean"])
    diff_lt2_tr_va = abs(s_va["phones_lt2_rate"] - s_tr["phones_lt2_rate"])
    diff_lt2_te_va = abs(s_va["phones_lt2_rate"] - s_te["phones_lt2_rate"])

    assertions = {
        "zero_speaker_overlap": True,
        "total_speakers_250": (s_tr["speakers"] + s_va["speakers"] + s_te["speakers"]) == 250,
        "total_utterances_5000": (s_tr["utterances"] + s_va["utterances"] + s_te["utterances"]) == 5000,
        "zero_oov_phones": len(oov_counter) == 0,
        "val_vs_train_total_within_0_10": diff_tot_tr_va <= 0.10,
        "val_vs_train_lt2_within_1pct": diff_lt2_tr_va <= 0.01,
    }
    for k, v in assertions.items():
        assert v, f"Protocol assertion failed: {k}"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for fname, recs in [
        ("train_105.jsonl", train_105_recs),
        ("val_20.jsonl", val_20_recs),
        ("official_test_125.jsonl", test_recs),
    ]:
        atomic_write_text(
            PROCESSED_DIR / fname,
            "\n".join(json.dumps(r) for r in recs) + "\n",
        )

    report = {
        "seed": args.seed,
        "excluded_fields": ["completeness", "fluency"],
        "vocab_size": len(vocab),
        "oov_phones": dict(oov_counter),
        "splits": {
            "train_105": s_tr,
            "val_20": s_va,
            "official_test_125": s_te,
        },
        "balance_deltas": {
            "val_minus_train_total_mean": round(s_va["total_mean"] - s_tr["total_mean"], 4),
            "val_minus_test_total_mean": round(s_va["total_mean"] - s_te["total_mean"], 4),
            "val_minus_train_lt2_rate": round(s_va["phones_lt2_rate"] - s_tr["phones_lt2_rate"], 6),
            "val_minus_test_lt2_rate": round(s_va["phones_lt2_rate"] - s_te["phones_lt2_rate"], 6),
        },
        "assertions": assertions,
        "all_passed": all(assertions.values()),
    }
    atomic_write_text(PROCESSED_DIR / "split_audit_report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
