#!/usr/bin/env python3
"""Build a lightweight Colab-ready .tar.gz bundle for Task A (SpeechOcean762).

Packages processed Task A manifests (`train_105`, `val_20`, `official_test_125`,
`split_audit_report.json`) and `extract_task_a_features.py`.
Audio (`speechocean762.tar.gz`) and `best_ctc_foundation` can be referenced directly
from Google Drive or optionally included via `--include-audio`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "speechocean762" / "processed"
EXTRACTED_ROOT = REPO_ROOT / "pronunciation_research" / "datasets" / "speechocean762" / "extracted" / "speechocean762"
SCRIPT_PATH = REPO_ROOT / "pronunciation_research" / "scripts" / "extract_task_a_features.py"
DEFAULT_OUT = REPO_ROOT / "pronunciation_research" / "datasets" / "speechocean762" / "colab_bundle" / "speechocean762_task_a_colab_bundle.tar.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Task A Colab bundle.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--include-audio", action="store_true")
    args = parser.parse_args()

    required = [
        PROCESSED_DIR / "train_105.jsonl",
        PROCESSED_DIR / "val_20.jsonl",
        PROCESSED_DIR / "official_test_125.jsonl",
        PROCESSED_DIR / "split_audit_report.json",
        SCRIPT_PATH,
    ]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required Task A file: {p}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for p in required[:4]:
            tf.add(p, arcname=f"processed/{p.name}")
        tf.add(SCRIPT_PATH, arcname="scripts/extract_task_a_features.py")
        if args.include_audio:
            wave_dir = EXTRACTED_ROOT / "WAVE"
            for wav in sorted(wave_dir.rglob("*.WAV")):
                rel = wav.relative_to(EXTRACTED_ROOT).as_posix()
                tf.add(wav, arcname=rel)
    tmp.replace(args.output)
    print(f"Created Task A Colab bundle: {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
