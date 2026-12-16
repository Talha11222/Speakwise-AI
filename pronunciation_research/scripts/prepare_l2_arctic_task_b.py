#!/usr/bin/env python3
"""Prepare reproducible L2-ARCTIC v5.0 Task B splits and normalized annotations.

Implements the approved Mission 3.6 Task B methodology:
- Scenario A: 12/6/6 speaker-disjoint read-speech split (all 3,599 utterances)
- Scenario B: 12/6/6 speaker-disjoint + 184/59/57 prompt-disjoint read-speech split
- Suitcase: Speaker-aligned spontaneous-speech split (10/6/6 speakers)
- Normalization: l2arctic-arpabet39-v1 with explicit 8-entry anomaly override table
  and 2 unresolved exclusions.

Strictly preserves all original archives and extracted source files untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_ZIP = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "original" / "l2arctic_release_v5.0.zip"
EXTRACTED_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "extracted"
PROCESSED_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "processed"

EXPECTED_ARCHIVE_SHA256 = "490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda"
NORM_VERSION = "l2arctic-arpabet39-v1"

ARPABET_39 = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH",
    "T", "TH", "V", "W", "Y", "Z", "ZH",
})

SILENCE_TOKENS = frozenset({"", "sil", "sp", "spn", "SIL", "SP", "SPN"})

SPEAKER_META = {
    "ABA": ("M", "Arabic"), "SKA": ("F", "Arabic"), "YBAA": ("M", "Arabic"), "ZHAA": ("F", "Arabic"),
    "BWC": ("M", "Chinese"), "LXC": ("F", "Chinese"), "NCC": ("F", "Chinese"), "TXHC": ("M", "Chinese"),
    "ASI": ("M", "Hindi"), "RRBI": ("M", "Hindi"), "SVBI": ("F", "Hindi"), "TNI": ("F", "Hindi"),
    "HJK": ("F", "Korean"), "HKK": ("M", "Korean"), "YDCK": ("F", "Korean"), "YKWK": ("M", "Korean"),
    "EBVS": ("M", "Spanish"), "ERMS": ("M", "Spanish"), "MBMPS": ("F", "Spanish"), "NJS": ("F", "Spanish"),
    "HQTV": ("M", "Vietnamese"), "PNV": ("F", "Vietnamese"), "THV": ("F", "Vietnamese"), "TLV": ("M", "Vietnamese"),
}

APPROVED_SPEAKER_SPLIT = {
    "train": ["ABA", "ASI", "BWC", "EBVS", "HJK", "HKK", "HQTV", "LXC", "MBMPS", "PNV", "SKA", "SVBI"],
    "val": ["ERMS", "NCC", "RRBI", "THV", "YBAA", "YDCK"],
    "test": ["NJS", "TLV", "TNI", "TXHC", "YKWK", "ZHAA"],
}

# Explicit, individually verified keyboard-anomaly overrides keyed by (source_file, raw_label).
# No blanket punctuation-stripping regex is permitted.
EXPLICIT_OVERRIDES = {
    ("ABA/annotation/arctic_a0025.TextGrid", "ER)"): {
        "override_id": "OVR-01",
        "interpreted_raw": "ER0",
        "reason": "Shift+0 typo for ER0; forced alignment confirms ER0 in word 'cooler'.",
    },
    ("BWC/annotation/arctic_a0434.TextGrid", "D_"): {
        "override_id": "OVR-02",
        "interpreted_raw": "D",
        "reason": "Trailing underscore typo on D; forced alignment confirms D in word 'pounds'.",
    },
    ("NCC/annotation/arctic_a0051.TextGrid", "sil,AH),a"): {
        "override_id": "OVR-03",
        "interpreted_raw": "sil,AH0,a",
        "reason": "Shift+0 typo for AH0; IPA tier confirms schwa addition 'sil,ə,a' in 'faintly'.",
    },
    ("SVBI/annotation/arctic_a0365.TextGrid", "V,V8,s"): {
        "override_id": "OVR-04",
        "interpreted_raw": "V,V*,s",
        "reason": "Unshifted '8' instead of Shift+8 '*'; IPA tier confirms 'v,v*,s' in 'even'.",
    },
    ("TXHC/annotation/arctic_b0418.TextGrid", "W`"): {
        "override_id": "OVR-05",
        "interpreted_raw": "W",
        "reason": "Stray backtick typo on W; forced alignment confirms W in word 'willowy'.",
    },
    ("TXHC/annotation/arctic_b0488.TextGrid", "V``"): {
        "override_id": "OVR-06",
        "interpreted_raw": "V",
        "reason": "Stray backticks typo on V; forced alignment confirms V in word 'ourselves'.",
    },
    ("suitcase_corpus/annotation/txhc.TextGrid", "R,ER),s"): {
        "override_id": "OVR-07",
        "interpreted_raw": "R,ER0,s",
        "reason": "Shift+0 typo for ER0; IPA tier confirms 'ɹ,ɚ,s' in word 'separate'.",
    },
    ("suitcase_corpus/annotation/ybaa.TextGrid", "AO1,AH!,s"): {
        "override_id": "OVR-08",
        "interpreted_raw": "AO1,AH1,s",
        "reason": "Shift+1 typo for AH1; IPA tier confirms 'ɒ,ʌ,s' in word 'wrong'.",
    },
}

UNRESOLVED_EXCLUSIONS = {
    ("ERMS/annotation/arctic_a0097.TextGrid", "Y_"): {
        "exclusion_id": "EXC-01",
        "reason": "IPA tier marks substitution 'j,d͡ʒ,s' in 'you' while phones tier has 'Y_'; unresolved conflict.",
    },
    ("HJK/annotation/arctic_a0104.TextGrid", "Z_"): {
        "exclusion_id": "EXC-02",
        "reason": "IPA tier marks substitution 'z,dz,s' in 'was' while phones tier has 'Z_'; unresolved conflict.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_phones_tier(text: str) -> list[tuple[float, float, str]]:
    intervals = []
    current_tier = None
    xmin = xmax = None
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if s.startswith("name = "):
            m = re.match(r'name\s*=\s*"(.*)"', s)
            current_tier = m.group(1) if m else None
        elif current_tier == "phones":
            if s.startswith("xmin = "):
                xmin = float(s.split("=", 1)[1].strip())
            elif s.startswith("xmax = "):
                xmax = float(s.split("=", 1)[1].strip())
            elif s.startswith("text = "):
                m = re.match(r'text\s*=\s*"(.*)"$', s)
                val = m.group(1) if m else s.split("=", 1)[1].strip().strip('"')
                intervals.append((xmin, xmax, val))
    return intervals


def normalize_single_phone(sym: str) -> tuple[str | None, int | None, bool]:
    """Normalize one phone symbol to (norm_phone, stress_digit, is_accented)."""
    s = sym.strip()
    if s.lower() == "sil":
        return "SIL", None, False
    if s.lower() == "err":
        return "ERR", None, False

    is_accented = "*" in s
    s_no_star = s.replace("*", "").upper()

    stress = None
    if s_no_star and s_no_star[-1] in ("0", "1", "2"):
        stress = int(s_no_star[-1])
        base = s_no_star[:-1]
    else:
        base = s_no_star

    if base == "AX":
        base = "AH"

    if base not in ARPABET_39:
        raise ValueError(f"Unmapped normalized phone symbol: {sym!r} -> {base!r}")
    return base, stress, is_accented


def normalize_interval(
    *,
    subset: str,
    speaker_id: str,
    l1: str,
    gender: str,
    prompt_id: str | None,
    source_file: str,
    interval_index: int,
    xmin: float,
    xmax: float,
    raw_label: str,
    override_log: list[dict],
    exclusion_log: list[dict],
) -> dict:
    # Check unresolved exclusions first
    excl_key = (source_file, raw_label)
    if excl_key in UNRESOLVED_EXCLUSIONS:
        info = UNRESOLVED_EXCLUSIONS[excl_key]
        exclusion_log.append({
            "exclusion_id": info["exclusion_id"],
            "subset": subset,
            "speaker_id": speaker_id,
            "l1": l1,
            "prompt_id": prompt_id,
            "source_file": source_file,
            "interval_index": interval_index,
            "xmin_sec": xmin,
            "xmax_sec": xmax,
            "raw_label": raw_label,
            "reason": info["reason"],
        })
        return {
            "norm_version": NORM_VERSION,
            "subset": subset,
            "speaker_id": speaker_id,
            "l1": l1,
            "gender": gender,
            "prompt_id": prompt_id,
            "source_file": source_file,
            "interval_index": interval_index,
            "xmin_sec": xmin,
            "xmax_sec": xmax,
            "raw_label": raw_label,
            "original_cpl": raw_label.strip(),
            "original_ppl": raw_label.strip(),
            "error_type": "unresolved",
            "phonemic_only_error_type": "unresolved",
            "norm_cpl": None,
            "norm_ppl": None,
            "cpl_stress": None,
            "ppl_stress": None,
            "is_accented": False,
            "is_unidentifiable_err": False,
            "is_same_phone_after_norm": False,
            "is_accent_only_deviation": False,
            "override_applied": None,
            "review_status": "excluded_unresolved",
            "exclusion_reason": info["reason"],
        }

    # Check explicit override table
    override_id = None
    working_raw = raw_label
    ovr_key = (source_file, raw_label)
    if ovr_key in EXPLICIT_OVERRIDES:
        ovr = EXPLICIT_OVERRIDES[ovr_key]
        override_id = ovr["override_id"]
        working_raw = ovr["interpreted_raw"]
        override_log.append({
            "override_id": override_id,
            "subset": subset,
            "speaker_id": speaker_id,
            "l1": l1,
            "prompt_id": prompt_id,
            "source_file": source_file,
            "interval_index": interval_index,
            "xmin_sec": xmin,
            "xmax_sec": xmax,
            "raw_label": raw_label,
            "interpreted_raw": working_raw,
            "reason": ovr["reason"],
        })

    stripped = working_raw.strip()

    # Silence / non-speech intervals
    if "," not in stripped and stripped in SILENCE_TOKENS:
        tok = stripped.upper() if stripped else "EMPTY"
        return {
            "norm_version": NORM_VERSION,
            "subset": subset,
            "speaker_id": speaker_id,
            "l1": l1,
            "gender": gender,
            "prompt_id": prompt_id,
            "source_file": source_file,
            "interval_index": interval_index,
            "xmin_sec": xmin,
            "xmax_sec": xmax,
            "raw_label": raw_label,
            "original_cpl": stripped,
            "original_ppl": stripped,
            "error_type": "silence",
            "phonemic_only_error_type": "silence",
            "norm_cpl": tok,
            "norm_ppl": tok,
            "cpl_stress": None,
            "ppl_stress": None,
            "is_accented": False,
            "is_unidentifiable_err": False,
            "is_same_phone_after_norm": False,
            "is_accent_only_deviation": False,
            "override_applied": override_id,
            "review_status": "silence",
            "exclusion_reason": None,
        }

    # Error interval: CPL,PPL,flag
    if "," in stripped:
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) != 3 or parts[2].lower() not in ("s", "d", "a"):
            raise ValueError(f"Malformed S/D/I tag in {source_file} idx={interval_index}: {raw_label!r}")
        cpl_raw, ppl_raw, flag = parts[0], parts[1], parts[2].lower()
        error_type = {"s": "substitution", "d": "deletion", "a": "addition"}[flag]
        norm_cpl, cpl_stress, cpl_acc = normalize_single_phone(cpl_raw)
        norm_ppl, ppl_stress, ppl_acc = normalize_single_phone(ppl_raw)
        is_accented = cpl_acc or ppl_acc
        is_err = (norm_ppl == "ERR")
        is_same = (error_type == "substitution" and not is_err and norm_cpl == norm_ppl)
        is_accent_only = is_same and is_accented
        phonemic_only_type = "correct" if is_accent_only else error_type
        return {
            "norm_version": NORM_VERSION,
            "subset": subset,
            "speaker_id": speaker_id,
            "l1": l1,
            "gender": gender,
            "prompt_id": prompt_id,
            "source_file": source_file,
            "interval_index": interval_index,
            "xmin_sec": xmin,
            "xmax_sec": xmax,
            "raw_label": raw_label,
            "original_cpl": cpl_raw,
            "original_ppl": ppl_raw,
            "error_type": error_type,
            "phonemic_only_error_type": phonemic_only_type,
            "norm_cpl": norm_cpl,
            "norm_ppl": norm_ppl,
            "cpl_stress": cpl_stress,
            "ppl_stress": ppl_stress,
            "is_accented": is_accented,
            "is_unidentifiable_err": is_err,
            "is_same_phone_after_norm": is_same,
            "is_accent_only_deviation": is_accent_only,
            "override_applied": override_id,
            "review_status": "valid",
            "exclusion_reason": None,
        }

    # Correct speech phone
    norm_p, p_stress, p_acc = normalize_single_phone(stripped)
    return {
        "norm_version": NORM_VERSION,
        "subset": subset,
        "speaker_id": speaker_id,
        "l1": l1,
        "gender": gender,
        "prompt_id": prompt_id,
        "source_file": source_file,
        "interval_index": interval_index,
        "xmin_sec": xmin,
        "xmax_sec": xmax,
        "raw_label": raw_label,
        "original_cpl": stripped,
        "original_ppl": stripped,
        "error_type": "correct",
        "phonemic_only_error_type": "correct",
        "norm_cpl": norm_p,
        "norm_ppl": norm_p,
        "cpl_stress": p_stress,
        "ppl_stress": p_stress,
        "is_accented": p_acc,
        "is_unidentifiable_err": False,
        "is_same_phone_after_norm": False,
        "is_accent_only_deviation": False,
        "override_applied": override_id,
        "review_status": "valid",
        "exclusion_reason": None,
    }


def assign_prompts_60_20_20(plist: list[str]) -> tuple[set[str], set[str], set[str]]:
    tr, va, te = set(), set(), set()
    for i, p in enumerate(plist):
        r = i % 5
        if r in (0, 1, 2):
            tr.add(p)
        elif r == 3:
            va.add(p)
        else:
            te.add(p)
    return tr, va, te


def summarize_records(records: list[dict]) -> dict:
    all_c = Counter()
    phonemic_c = Counter()
    excluded = 0
    silence = 0
    for r in records:
        if r["review_status"] == "excluded_unresolved":
            excluded += 1
            continue
        if r["review_status"] == "silence":
            silence += 1
            continue
        all_c[r["error_type"]] += 1
        phonemic_c[r["phonemic_only_error_type"]] += 1
    return {
        "total_intervals": len(records),
        "silence_intervals": silence,
        "excluded_unresolved": excluded,
        "valid_speech_or_error_intervals": sum(all_c.values()),
        "all_errors_view": {
            "correct": all_c["correct"],
            "substitution": all_c["substitution"],
            "deletion": all_c["deletion"],
            "addition": all_c["addition"],
        },
        "phonemic_only_view": {
            "correct": phonemic_c["correct"],
            "substitution": phonemic_c["substitution"],
            "deletion": phonemic_c["deletion"],
            "addition": phonemic_c["addition"],
        },
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main() -> None:
    archive_sha256 = sha256_file(ORIGINAL_ZIP)
    if archive_sha256 != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError(
            f"Source archive SHA-256 mismatch: expected {EXPECTED_ARCHIVE_SHA256}, got {archive_sha256}"
        )

    spk_to_part = {spk: part for part, spks in APPROVED_SPEAKER_SPLIT.items() for spk in spks}

    override_log: list[dict] = []
    exclusion_log: list[dict] = []

    read_utterances = []
    suitcase_utterances = []
    prompt_to_spks = defaultdict(set)
    prompt_to_l1s = defaultdict(set)

    # 1. Read and normalize all read-speech manual annotations
    for spk in sorted(SPEAKER_META.keys()):
        gender, l1 = SPEAKER_META[spk]
        zpath = EXTRACTED_DIR / f"{spk}.zip"
        with zipfile.ZipFile(zpath, "r") as zf:
            ann_files = sorted(
                x for x in zf.namelist()
                if "/annotation/" in x and x.endswith(".TextGrid") and not os.path.basename(x).startswith("._")
            )
            for ann_path in ann_files:
                prompt_id = os.path.splitext(os.path.basename(ann_path))[0]
                prompt_to_spks[prompt_id].add(spk)
                prompt_to_l1s[prompt_id].add(l1)
                txt = zf.read(ann_path).decode("utf-8", errors="strict")
                intervals = parse_phones_tier(txt)
                recs = [
                    normalize_interval(
                        subset="read",
                        speaker_id=spk,
                        l1=l1,
                        gender=gender,
                        prompt_id=prompt_id,
                        source_file=ann_path,
                        interval_index=idx,
                        xmin=xmin,
                        xmax=xmax,
                        raw_label=raw_val,
                        override_log=override_log,
                        exclusion_log=exclusion_log,
                    )
                    for idx, (xmin, xmax, raw_val) in enumerate(intervals)
                ]
                read_utterances.append({
                    "speaker_id": spk,
                    "l1": l1,
                    "gender": gender,
                    "prompt_id": prompt_id,
                    "source_file": ann_path,
                    "wav_file": ann_path.replace("/annotation/", "/wav/").replace(".TextGrid", ".wav"),
                    "transcript_file": ann_path.replace("/annotation/", "/transcript/").replace(".TextGrid", ".txt"),
                    "partition": spk_to_part[spk],
                    "records": recs,
                })

    # 2. Read and normalize all Suitcase Corpus manual annotations
    with zipfile.ZipFile(EXTRACTED_DIR / "suitcase_corpus.zip", "r") as zf:
        ann_files = sorted(
            x for x in zf.namelist()
            if "/annotation/" in x and x.endswith(".TextGrid") and not os.path.basename(x).startswith("._")
        )
        for ann_path in ann_files:
            spk = os.path.splitext(os.path.basename(ann_path))[0].upper()
            gender, l1 = SPEAKER_META[spk]
            txt = zf.read(ann_path).decode("utf-8", errors="strict")
            intervals = parse_phones_tier(txt)
            recs = [
                normalize_interval(
                    subset="suitcase",
                    speaker_id=spk,
                    l1=l1,
                    gender=gender,
                    prompt_id=f"suitcase_{spk.lower()}",
                    source_file=ann_path,
                    interval_index=idx,
                    xmin=xmin,
                    xmax=xmax,
                    raw_label=raw_val,
                    override_log=override_log,
                    exclusion_log=exclusion_log,
                )
                for idx, (xmin, xmax, raw_val) in enumerate(intervals)
            ]
            suitcase_utterances.append({
                "speaker_id": spk,
                "l1": l1,
                "gender": gender,
                "source_file": ann_path,
                "wav_file": ann_path.replace("/annotation/", "/wav/").replace(".TextGrid", ".wav"),
                "transcript_file": ann_path.replace("/annotation/", "/transcript/").replace(".TextGrid", ".txt"),
                "partition": spk_to_part[spk],
                "records": recs,
            })

    # 3. Scenario A outputs
    scen_a_dir = PROCESSED_DIR / "scenario_a"
    scen_a_manifest = {"scenario": "scenario_a", "description": "Speaker-disjoint 12/6/6 read-speech split", "partitions": {}}
    scen_a_summary = {}
    for part in ("train", "val", "test"):
        part_utts = [u for u in read_utterances if u["partition"] == part]
        part_recs = [r for u in part_utts for r in u["records"]]
        write_jsonl(scen_a_dir / f"{part}_annotations.jsonl", part_recs)
        summary = summarize_records(part_recs)
        scen_a_summary[part] = {"utterances": len(part_utts), **summary}
        scen_a_manifest["partitions"][part] = {
            "speakers": sorted(APPROVED_SPEAKER_SPLIT[part]),
            "l1_groups": sorted({SPEAKER_META[s][1] for s in APPROVED_SPEAKER_SPLIT[part]}),
            "utterance_count": len(part_utts),
            "utterances": [
                {
                    "speaker_id": u["speaker_id"],
                    "l1": u["l1"],
                    "gender": u["gender"],
                    "prompt_id": u["prompt_id"],
                    "source_file": u["source_file"],
                    "wav_file": u["wav_file"],
                    "transcript_file": u["transcript_file"],
                }
                for u in part_utts
            ],
            "counts": summary,
        }
    write_json(scen_a_dir / "split_manifest.json", scen_a_manifest)

    # 4. Scenario B prompt partitions (184 / 59 / 57)
    common_prompts = sorted(p for p, spks in prompt_to_spks.items() if len(spks) >= 20)
    other_prompts = sorted(p for p, spks in prompt_to_spks.items() if len(spks) < 20)
    tr_c, va_c, te_c = assign_prompts_60_20_20(common_prompts)
    tr_o, va_o, te_o = set(), set(), set()
    for l1 in sorted({v[1] for v in SPEAKER_META.values()}):
        l1_p = sorted(p for p in other_prompts if l1 in prompt_to_l1s[p] and len(prompt_to_l1s[p]) == 1)
        a, b, c = assign_prompts_60_20_20(l1_p)
        tr_o |= a
        va_o |= b
        te_o |= c
    rem = sorted(set(other_prompts) - tr_o - va_o - te_o)
    a, b, c = assign_prompts_60_20_20(rem)
    tr_o |= a
    va_o |= b
    te_o |= c

    prompt_split = {
        "train": sorted(tr_c | tr_o),
        "val": sorted(va_c | va_o),
        "test": sorted(te_c | te_o),
    }
    prompt_to_part = {p: part for part, plist in prompt_split.items() for p in plist}

    scen_b_dir = PROCESSED_DIR / "scenario_b"
    scen_b_manifest = {"scenario": "scenario_b", "description": "Speaker-disjoint 12/6/6 + prompt-disjoint 184/59/57 read-speech split", "partitions": {}}
    scen_b_summary = {}
    scen_b_excluded = []

    for u in read_utterances:
        p_part = prompt_to_part[u["prompt_id"]]
        if u["partition"] != p_part:
            scen_b_excluded.append({
                "speaker_id": u["speaker_id"],
                "l1": u["l1"],
                "speaker_partition": u["partition"],
                "prompt_id": u["prompt_id"],
                "prompt_partition": p_part,
                "source_file": u["source_file"],
                "reason": "speaker_partition != prompt_partition",
            })

    for part in ("train", "val", "test"):
        part_utts = [u for u in read_utterances if u["partition"] == part and prompt_to_part[u["prompt_id"]] == part]
        part_recs = [r for u in part_utts for r in u["records"]]
        write_jsonl(scen_b_dir / f"{part}_annotations.jsonl", part_recs)
        summary = summarize_records(part_recs)
        scen_b_summary[part] = {"utterances": len(part_utts), "prompts": len(prompt_split[part]), **summary}
        scen_b_manifest["partitions"][part] = {
            "speakers": sorted(APPROVED_SPEAKER_SPLIT[part]),
            "l1_groups": sorted({SPEAKER_META[s][1] for s in APPROVED_SPEAKER_SPLIT[part]}),
            "prompts": prompt_split[part],
            "prompt_count": len(prompt_split[part]),
            "utterance_count": len(part_utts),
            "utterances": [
                {
                    "speaker_id": u["speaker_id"],
                    "l1": u["l1"],
                    "gender": u["gender"],
                    "prompt_id": u["prompt_id"],
                    "source_file": u["source_file"],
                    "wav_file": u["wav_file"],
                    "transcript_file": u["transcript_file"],
                }
                for u in part_utts
            ],
            "counts": summary,
        }
    write_json(scen_b_dir / "split_manifest.json", scen_b_manifest)
    write_json(scen_b_dir / "excluded_utterances.json", {
        "excluded_count": len(scen_b_excluded),
        "excluded_utterances": scen_b_excluded,
    })

    # 5. Suitcase outputs
    suit_dir = PROCESSED_DIR / "suitcase"
    suit_manifest = {
        "scenario": "suitcase",
        "description": "Speaker-aligned spontaneous Suitcase Corpus split (10/6/6 speakers, kept separate from read speech)",
        "small_sample_warning": "Addition class (a) has small counts in val (20) and test (28); report with sample-size caveats.",
        "partitions": {},
    }
    suit_summary = {}
    for part in ("train", "val", "test"):
        part_utts = [u for u in suitcase_utterances if u["partition"] == part]
        part_recs = [r for u in part_utts for r in u["records"]]
        write_jsonl(suit_dir / f"{part}_annotations.jsonl", part_recs)
        summary = summarize_records(part_recs)
        suit_summary[part] = {"speakers": len(part_utts), **summary}
        suit_manifest["partitions"][part] = {
            "speakers": sorted(u["speaker_id"] for u in part_utts),
            "l1_groups": sorted({u["l1"] for u in part_utts}),
            "utterance_count": len(part_utts),
            "utterances": [
                {
                    "speaker_id": u["speaker_id"],
                    "l1": u["l1"],
                    "gender": u["gender"],
                    "source_file": u["source_file"],
                    "wav_file": u["wav_file"],
                    "transcript_file": u["transcript_file"],
                }
                for u in part_utts
            ],
            "counts": summary,
        }
    write_json(suit_dir / "split_manifest.json", suit_manifest)

    # 6. Override & exclusion audit + dataset metadata
    write_json(PROCESSED_DIR / "override_and_exclusion_audit.json", {
        "norm_version": NORM_VERSION,
        "overrides_applied_count": len(override_log),
        "overrides_applied": override_log,
        "unresolved_exclusions_count": len(exclusion_log),
        "unresolved_exclusions": exclusion_log,
        "scenario_b_excluded_utterances_count": len(scen_b_excluded),
    })

    write_json(PROCESSED_DIR / "dataset_metadata.json", {
        "dataset_name": "L2-ARCTIC v5.0 Task B Processed",
        "source_archive": "pronunciation_research/datasets/l2_arctic/original/l2arctic_release_v5.0.zip",
        "source_archive_sha256": archive_sha256,
        "norm_version": NORM_VERSION,
        "arpabet_inventory_size": len(ARPABET_39),
        "arpabet_inventory": sorted(ARPABET_39),
        "split_policy": {
            "speaker_allocation": APPROVED_SPEAKER_SPLIT,
            "scenario_b_prompt_counts": {k: len(v) for k, v in prompt_split.items()},
        },
        "phonemic_only_derivation_rule": (
            "phonemic_only_error_type = 'correct' if (error_type == 'substitution' and "
            "norm_cpl == norm_ppl and is_accented) else error_type"
        ),
        "counts": {
            "scenario_a": scen_a_summary,
            "scenario_b": scen_b_summary,
            "suitcase": suit_summary,
        },
    })
    print("Prepared Task B dataset successfully.")


if __name__ == "__main__":
    main()
