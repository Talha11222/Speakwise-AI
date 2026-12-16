#!/usr/bin/env python3
"""Automated validation suite for L2-ARCTIC v5.0 Task B processed artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PREP_SCRIPT = REPO_ROOT / "pronunciation_research" / "scripts" / "prepare_l2_arctic_task_b.py"
ORIGINAL_ZIP = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "original" / "l2arctic_release_v5.0.zip"
EXTRACTED_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "extracted"
PROCESSED_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "processed"

EXPECTED_ARCHIVE_SHA256 = "490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda"
ARPABET_39 = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH",
    "T", "TH", "V", "W", "Y", "Z", "ZH",
})
SPECIAL_TOKENS = frozenset({"SIL", "SP", "SPN", "EMPTY", "ERR"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def snapshot_processed_hashes() -> dict[str, str]:
    hashes = {}
    for p in sorted(PROCESSED_DIR.rglob("*")):
        if p.is_file():
            hashes[str(p.relative_to(PROCESSED_DIR))] = sha256_file(p)
    return hashes


def main() -> None:
    results = []

    def record_check(name: str, passed: bool, detail: str) -> None:
        results.append((name, passed, detail))
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not passed:
            raise AssertionError(f"Validation check failed: {name} -> {detail}")

    # 1. Source archive hash
    actual_sha = sha256_file(ORIGINAL_ZIP)
    record_check("source_archive_sha256", actual_sha == EXPECTED_ARCHIVE_SHA256, actual_sha)

    # 2. Extracted corpus unchanged (all 25 inner ZIPs pass CRC check)
    inner_zips = sorted(EXTRACTED_DIR.glob("*.zip"))
    bad_zips = []
    for zp in inner_zips:
        with zipfile.ZipFile(zp, "r") as zf:
            if zf.testzip() is not None:
                bad_zips.append(zp.name)
    record_check("extracted_corpus_intact", len(inner_zips) == 25 and not bad_zips, f"25 inner zips intact, bad={bad_zips}")

    meta = load_json(PROCESSED_DIR / "dataset_metadata.json")
    audit = load_json(PROCESSED_DIR / "override_and_exclusion_audit.json")

    # 3 & 4 & 5 & 6 & 7: Split manifests checks
    for scen in ("scenario_a", "scenario_b", "suitcase"):
        man = load_json(PROCESSED_DIR / scen / "split_manifest.json")
        parts = man["partitions"]
        spk_sets = {p: set(parts[p]["speakers"]) for p in ("train", "val", "test")}
        overlap = (spk_sets["train"] & spk_sets["val"]) | (spk_sets["train"] & spk_sets["test"]) | (spk_sets["val"] & spk_sets["test"])
        record_check(f"{scen}_no_speaker_overlap", len(overlap) == 0, f"counts={[len(spk_sets[p]) for p in ('train','val','test')]}")

        if scen in ("scenario_a", "scenario_b"):
            l1_ok = all(len(parts[p]["l1_groups"]) == 6 for p in ("train", "val", "test"))
            record_check(f"{scen}_6_l1_coverage", l1_ok, "6/6 L1s in train, val, test")

        # Unique utterances within scenario
        seen_files = []
        for p in ("train", "val", "test"):
            seen_files.extend(u["source_file"] for u in parts[p]["utterances"])
        record_check(f"{scen}_unique_utterances", len(seen_files) == len(set(seen_files)), f"total={len(seen_files)}")

    # Scenario A preserves all 3,599 read annotations
    sa_man = load_json(PROCESSED_DIR / "scenario_a" / "split_manifest.json")
    sa_total = sum(sa_man["partitions"][p]["utterance_count"] for p in ("train", "val", "test"))
    record_check("scenario_a_preserves_all_read", sa_total == 3599, f"utterances={sa_total}")

    # Scenario B zero prompt overlap & partition consistency
    sb_man = load_json(PROCESSED_DIR / "scenario_b" / "split_manifest.json")
    sb_excl = load_json(PROCESSED_DIR / "scenario_b" / "excluded_utterances.json")
    p_sets = {p: set(sb_man["partitions"][p]["prompts"]) for p in ("train", "val", "test")}
    p_overlap = (p_sets["train"] & p_sets["val"]) | (p_sets["train"] & p_sets["test"]) | (p_sets["val"] & p_sets["test"])
    sb_total = sum(sb_man["partitions"][p]["utterance_count"] for p in ("train", "val", "test"))
    record_check(
        "scenario_b_prompt_disjoint",
        len(p_overlap) == 0 and [len(p_sets[p]) for p in ("train", "val", "test")] == [184, 59, 57],
        f"prompt_counts={[len(p_sets[p]) for p in ('train','val','test')]}, overlap=0",
    )
    record_check(
        "scenario_b_utterance_accounting",
        sb_total + sb_excl["excluded_count"] == 3599,
        f"included={sb_total} + excluded={sb_excl['excluded_count']} = 3599",
    )

    # Suitcase separate check
    suit_man = load_json(PROCESSED_DIR / "suitcase" / "split_manifest.json")
    suit_utts = sum(suit_man["partitions"][p]["utterance_count"] for p in ("train", "val", "test"))
    record_check("suitcase_separate", suit_utts == 22, f"recordings={suit_utts}, train/val/test={[len(suit_man['partitions'][p]['speakers']) for p in ('train','val','test')]}")

    # 8, 9, 10, 11, 13, 14: Normalized JSONL checks
    allowed = ARPABET_39 | SPECIAL_TOKENS
    ovr_seen = Counter()
    excl_seen = Counter()
    for scen in ("scenario_a", "scenario_b", "suitcase"):
        for part in ("train", "val", "test"):
            recs = load_jsonl(PROCESSED_DIR / scen / f"{part}_annotations.jsonl")
            all_c = Counter()
            ph_c = Counter()
            excl_c = 0
            for r in recs:
                if r["override_applied"] and scen != "scenario_b":
                    ovr_seen[r["override_applied"]] += 1
                if r["review_status"] == "excluded_unresolved":
                    excl_c += 1
                    if scen != "scenario_b":
                        excl_seen[(r["source_file"], r["raw_label"])] += 1
                    assert r["norm_cpl"] is None and r["norm_ppl"] is None
                    continue
                assert r["norm_cpl"] in allowed, f"Bad norm_cpl {r}"
                assert r["norm_ppl"] in allowed, f"Bad norm_ppl {r}"
                if r["review_status"] == "valid":
                    all_c[r["error_type"]] += 1
                    ph_c[r["phonemic_only_error_type"]] += 1
                    # Raw error type preserved
                    if "," in r["raw_label"]:
                        raw_flag = r["raw_label"].strip().split(",")[-1].strip().lower()
                        expected_et = {"s": "substitution", "d": "deletion", "a": "addition"}[raw_flag]
                        assert r["error_type"] == expected_et, f"Error type mismatch: {r}"

            expected_meta = meta["counts"][scen][part]
            assert expected_meta["all_errors_view"]["correct"] == all_c["correct"]
            assert expected_meta["all_errors_view"]["substitution"] == all_c["substitution"]
            assert expected_meta["all_errors_view"]["deletion"] == all_c["deletion"]
            assert expected_meta["all_errors_view"]["addition"] == all_c["addition"]
            assert expected_meta["phonemic_only_view"]["correct"] == ph_c["correct"]
            assert expected_meta["phonemic_only_view"]["substitution"] == ph_c["substitution"]
            assert expected_meta["excluded_unresolved"] == excl_c

    record_check("normalized_inventory_and_views", True, "All tokens valid in 39-ARPAbet/special; all-errors & phonemic-only views match metadata")
    record_check("eight_overrides_exact", len(ovr_seen) == 8 and sum(ovr_seen.values()) == 8, f"applied={sorted(ovr_seen.keys())}")
    record_check("two_unresolved_excluded", len(excl_seen) == 2 and sum(excl_seen.values()) == 2, f"excluded={sorted(excl_seen.keys())}")

    # Verify S/D/I totals match README.md (14098/3420/1092 read; 1673/456/90 suitcase)
    sa_s = sum(meta["counts"]["scenario_a"][p]["all_errors_view"]["substitution"] for p in ("train", "val", "test"))
    sa_d = sum(meta["counts"]["scenario_a"][p]["all_errors_view"]["deletion"] for p in ("train", "val", "test"))
    sa_a = sum(meta["counts"]["scenario_a"][p]["all_errors_view"]["addition"] for p in ("train", "val", "test"))
    su_s = sum(meta["counts"]["suitcase"][p]["all_errors_view"]["substitution"] for p in ("train", "val", "test"))
    su_d = sum(meta["counts"]["suitcase"][p]["all_errors_view"]["deletion"] for p in ("train", "val", "test"))
    su_a = sum(meta["counts"]["suitcase"][p]["all_errors_view"]["addition"] for p in ("train", "val", "test"))
    record_check(
        "sdi_totals_match_corpus",
        (sa_s, sa_d, sa_a) == (14098, 3420, 1092) and (su_s, su_d, su_a) == (1673, 456, 90),
        f"read=({sa_s},{sa_d},{sa_a}), suitcase=({su_s},{su_d},{su_a})",
    )

    # 12. Verify no blanket punctuation-stripping rule exists in prepare script
    sys.path.insert(0, str(PREP_SCRIPT.parent))
    import prepare_l2_arctic_task_b as prep_mod
    rejected_unexpected = False
    try:
        prep_mod.normalize_single_phone("D_")
    except ValueError:
        rejected_unexpected = True
    record_check("no_blanket_punctuation_stripping", rejected_unexpected, "normalize_single_phone('D_') raises ValueError without explicit override")

    # 15. Idempotency / reproducibility check: re-run prepare script and compare all output hashes
    before_hashes = snapshot_processed_hashes()
    subprocess.run([sys.executable, str(PREP_SCRIPT)], check=True, stdout=subprocess.DEVNULL)
    after_hashes = snapshot_processed_hashes()
    record_check("deterministic_reproducibility", before_hashes == after_hashes, f"{len(after_hashes)} files byte-for-byte identical")

    print(f"\nALL {len(results)} VALIDATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
