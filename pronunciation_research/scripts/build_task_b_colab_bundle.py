#!/usr/bin/env python3
"""Build and verify a deterministic Colab-ready .tar.gz bundle for L2-ARCTIC Task B.

Packages ONLY the 3,621 annotated WAV files (3,599 read + 22 Suitcase), the 15
processed manifest/JSONL/metadata files, and a generated bundle_manifest.json.
Original archives, extracted files, and processed files remain untouched, and
raw WAV bytes are copied losslessly without resampling or re-encoding.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import wave
import zipfile
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]
L2_ROOT = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic"
EXTRACTED_DIR = L2_ROOT / "extracted"
PROCESSED_DIR = L2_ROOT / "processed"
DEFAULT_BUNDLE_PATH = L2_ROOT / "colab_bundle" / "l2_arctic_task_b_colab_bundle.tar.gz"

EXPECTED_SOURCE_ARCHIVE_SHA256 = "490d5a43e48b0af84f6bce8e766ad453e8cd670521d5876bb4d0741cca304fda"
EXPECTED_READ_COUNT = 3599
EXPECTED_SUITCASE_COUNT = 22
EXPECTED_PROCESSED_COUNT = 15


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_unique_utterances(jsonl_paths: list[Path], expected_subset: str) -> dict[tuple[str, str, str], str]:
    """Return {(subset, speaker_id, prompt_id): source_file} across given JSONL files."""
    mapping: dict[tuple[str, str, str], str] = {}
    for p in jsonl_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing processed annotation file: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                subset = rec["subset"]
                if subset != expected_subset:
                    raise ValueError(f"Expected subset={expected_subset!r}, got {subset!r} in {p}")
                key = (subset, rec["speaker_id"], rec["prompt_id"])
                src = rec["source_file"]
                if key in mapping and mapping[key] != src:
                    raise ValueError(f"Conflicting source_file for {key}: {mapping[key]} vs {src}")
                mapping[key] = src
    return mapping


def validate_wav_bytes(wav_bytes: bytes, label: str) -> dict:
    if not wav_bytes:
        raise ValueError(f"Empty WAV payload for {label}")
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
    if nframes <= 0 or framerate <= 0 or nchannels < 1 or sampwidth < 1:
        raise ValueError(
            f"Invalid WAV header for {label}: ch={nchannels}, sw={sampwidth}, sr={framerate}, frames={nframes}"
        )
    return {
        "sample_rate": framerate,
        "channels": nchannels,
        "sample_width_bytes": sampwidth,
        "num_frames": nframes,
        "duration_sec": round(nframes / framerate, 6),
        "size_bytes": len(wav_bytes),
        "sha256": sha256_bytes(wav_bytes),
    }


def add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    if "\\" in arcname:
        raise ValueError(f"Backslash not allowed in archive member: {arcname}")
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = 0o644
    info.mtime = 0
    tf.addfile(info, io.BytesIO(data))


def build_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> Path:
    # 1. Collect & assert exact utterance sets
    scen_a_files = [PROCESSED_DIR / "scenario_a" / f"{p}_annotations.jsonl" for p in ("train", "val", "test")]
    scen_b_files = [PROCESSED_DIR / "scenario_b" / f"{p}_annotations.jsonl" for p in ("train", "val", "test")]
    suit_files = [PROCESSED_DIR / "suitcase" / f"{p}_annotations.jsonl" for p in ("train", "val", "test")]

    read_utts = collect_unique_utterances(scen_a_files, "read")
    if len(read_utts) != EXPECTED_READ_COUNT:
        raise AssertionError(f"Expected {EXPECTED_READ_COUNT} unique read utterances, got {len(read_utts)}")

    scen_b_utts = collect_unique_utterances(scen_b_files, "read")
    if not set(scen_b_utts.keys()).issubset(set(read_utts.keys())):
        raise AssertionError("Scenario B contains utterances not present in Scenario A!")

    suitcase_utts = collect_unique_utterances(suit_files, "suitcase")
    if len(suitcase_utts) != EXPECTED_SUITCASE_COUNT:
        raise AssertionError(f"Expected {EXPECTED_SUITCASE_COUNT} unique suitcase utterances, got {len(suitcase_utts)}")

    # 2. Load raw WAV payloads from extracted/*.zip (read-only) & validate WAV headers
    archive_entries: list[tuple[str, bytes]] = []
    utterance_audio_map: dict[str, dict] = {}
    sample_rates = set()
    channel_counts = set()
    sample_widths = set()
    durations = []
    total_wav_bytes = 0

    # Group read utterances by speaker so each speaker ZIP is opened once
    read_by_spk: dict[str, list[tuple[str, str, str]]] = {}
    for (subset, spk, pid), src_tg in sorted(read_utts.items()):
        read_by_spk.setdefault(spk, []).append((subset, pid, src_tg))

    for spk, items in sorted(read_by_spk.items()):
        zpath = EXTRACTED_DIR / f"{spk}.zip"
        if not zpath.is_file():
            raise FileNotFoundError(f"Missing speaker archive: {zpath}")
        with zipfile.ZipFile(zpath, "r") as zf:
            for subset, pid, src_tg in items:
                inner_wav = src_tg.replace("/annotation/", "/wav/").replace(".TextGrid", ".wav")
                wav_bytes = zf.read(inner_wav)
                meta = validate_wav_bytes(wav_bytes, inner_wav)
                arc_rel = str(PurePosixPath("audio") / "read" / spk / f"{pid}.wav")
                archive_entries.append((arc_rel, wav_bytes))
                utterance_audio_map[f"{subset}|{spk}|{pid}"] = {
                    "audio_relpath": arc_rel,
                    "source_textgrid": src_tg,
                    **meta,
                }
                sample_rates.add(meta["sample_rate"])
                channel_counts.add(meta["channels"])
                sample_widths.add(meta["sample_width_bytes"])
                durations.append(meta["duration_sec"])
                total_wav_bytes += meta["size_bytes"]

    suit_zip = EXTRACTED_DIR / "suitcase_corpus.zip"
    if not suit_zip.is_file():
        raise FileNotFoundError(f"Missing suitcase archive: {suit_zip}")
    with zipfile.ZipFile(suit_zip, "r") as zf:
        for (subset, spk, pid), src_tg in sorted(suitcase_utts.items()):
            inner_wav = src_tg.replace("/annotation/", "/wav/").replace(".TextGrid", ".wav")
            wav_bytes = zf.read(inner_wav)
            meta = validate_wav_bytes(wav_bytes, inner_wav)
            canonical_name = PurePosixPath(inner_wav).name
            arc_rel = str(PurePosixPath("audio") / "suitcase" / canonical_name)
            archive_entries.append((arc_rel, wav_bytes))
            utterance_audio_map[f"{subset}|{spk}|{pid}"] = {
                "audio_relpath": arc_rel,
                "source_textgrid": src_tg,
                **meta,
            }
            sample_rates.add(meta["sample_rate"])
            channel_counts.add(meta["channels"])
            sample_widths.add(meta["sample_width_bytes"])
            durations.append(meta["duration_sec"])
            total_wav_bytes += meta["size_bytes"]

    # 3. Collect all 15 processed/ files
    processed_files = sorted(p for p in PROCESSED_DIR.rglob("*") if p.is_file())
    if len(processed_files) != EXPECTED_PROCESSED_COUNT:
        raise AssertionError(f"Expected {EXPECTED_PROCESSED_COUNT} processed files, found {len(processed_files)}")
    processed_sha_map: dict[str, str] = {}
    for p in processed_files:
        rel_posix = PurePosixPath("processed") / PurePosixPath(*p.relative_to(PROCESSED_DIR).parts)
        data = p.read_bytes()
        arc_rel = str(rel_posix)
        archive_entries.append((arc_rel, data))
        processed_sha_map[arc_rel] = sha256_bytes(data)

    # 4. Build bundle_manifest.json
    total_dur_sec = round(sum(durations), 3)
    manifest = {
        "bundle_version": "task-b-l2arctic-colab-v1",
        "norm_version": "l2arctic-arpabet39-v1",
        "source_archive_sha256": EXPECTED_SOURCE_ARCHIVE_SHA256,
        "counts": {
            "read_wav": len(read_utts),
            "suitcase_wav": len(suitcase_utts),
            "total_wav": len(read_utts) + len(suitcase_utts),
            "processed_files": len(processed_files),
        },
        "audio_summary": {
            "sample_rates_hz": sorted(sample_rates),
            "channel_counts": sorted(channel_counts),
            "sample_width_bytes": sorted(sample_widths),
            "min_duration_sec": min(durations),
            "max_duration_sec": max(durations),
            "total_duration_sec": total_dur_sec,
            "total_duration_hours": round(total_dur_sec / 3600.0, 4),
            "total_uncompressed_wav_bytes": total_wav_bytes,
        },
        "processed_file_sha256": processed_sha_map,
        "utterance_audio_map": utterance_audio_map,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    archive_entries.append(("bundle_manifest.json", manifest_bytes))

    # 5. Sort deterministically and write atomically
    archive_entries.sort(key=lambda x: x[0])
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_path, "w:gz", compresslevel=6) as tf:
        for arc_rel, data in archive_entries:
            add_bytes_to_tar(tf, arc_rel, data)
    os.replace(tmp_path, bundle_path)
    return bundle_path


def verify_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict:
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    with tarfile.open(bundle_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        names = [m.name for m in members]
        name_to_member = {m.name: m for m in members}

        # Check 2: Zero backslashes
        backslash_names = [n for n in names if "\\" in n]
        assert not backslash_names, f"Found backslashes in member names: {backslash_names[:5]}"

        # Check 1: Exact member counts
        read_wavs = [n for n in names if n.startswith("audio/read/") and n.endswith(".wav")]
        suit_wavs = [n for n in names if n.startswith("audio/suitcase/") and n.endswith(".wav")]
        proc_files = [n for n in names if n.startswith("processed/")]
        assert len(read_wavs) == EXPECTED_READ_COUNT, f"Expected {EXPECTED_READ_COUNT} read wavs, got {len(read_wavs)}"
        assert len(suit_wavs) == EXPECTED_SUITCASE_COUNT, f"Expected {EXPECTED_SUITCASE_COUNT} suitcase wavs, got {len(suit_wavs)}"
        assert len(proc_files) == EXPECTED_PROCESSED_COUNT, f"Expected {EXPECTED_PROCESSED_COUNT} processed files, got {len(proc_files)}"
        assert "bundle_manifest.json" in name_to_member
        assert len(names) == EXPECTED_READ_COUNT + EXPECTED_SUITCASE_COUNT + EXPECTED_PROCESSED_COUNT + 1

        manifest = json.loads(tf.extractfile(name_to_member["bundle_manifest.json"]).read().decode("utf-8"))

        # Check 4: All 15 processed/ files inside archive match disk SHA-256 byte-for-byte
        for arc_rel in proc_files:
            rel_on_disk = Path(*PurePosixPath(arc_rel).parts[1:])
            disk_sha = sha256_bytes((PROCESSED_DIR / rel_on_disk).read_bytes())
            tar_sha = sha256_bytes(tf.extractfile(name_to_member[arc_rel]).read())
            assert disk_sha == tar_sha, f"SHA-256 mismatch for {arc_rel}: disk={disk_sha} vs tar={tar_sha}"

        # Check 3: Every (subset, speaker_id, prompt_id) across all 9 JSONLs resolves to a non-empty .wav member
        all_9_jsonls = [
            PROCESSED_DIR / scen / f"{part}_annotations.jsonl"
            for scen in ("scenario_a", "scenario_b", "suitcase")
            for part in ("train", "val", "test")
        ]
        resolved_keys = set()
        u_map = manifest["utterance_audio_map"]
        for jp in all_9_jsonls:
            with jp.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    k = f"{rec['subset']}|{rec['speaker_id']}|{rec['prompt_id']}"
                    if k in resolved_keys:
                        continue
                    assert k in u_map, f"Missing key in utterance_audio_map: {k}"
                    arc_wav = u_map[k]["audio_relpath"]
                    assert arc_wav in name_to_member, f"Missing wav in tar: {arc_wav}"
                    assert name_to_member[arc_wav].size > 0, f"Empty wav in tar: {arc_wav}"
                    resolved_keys.add(k)

        return {
            "bundle_path": str(bundle_path),
            "compressed_bytes": bundle_path.stat().st_size,
            "total_members": len(names),
            "read_wav_count": len(read_wavs),
            "suitcase_wav_count": len(suit_wavs),
            "processed_files_verified": len(proc_files),
            "unique_jsonl_utterances_resolved": len(resolved_keys),
            "audio_summary": manifest["audio_summary"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify L2-ARCTIC Task B Colab bundle")
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if not args.verify_only:
        out = build_bundle(args.bundle_path)
        print(f"Built bundle: {out}")
    summary = verify_bundle(args.bundle_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
