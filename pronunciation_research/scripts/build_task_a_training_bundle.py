#!/usr/bin/env python3
"""Package Task A training scripts into a tiny .tar.gz bundle for Google Colab."""

from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "pronunciation_research" / "scripts"
OUT_PATH = (
    REPO_ROOT
    / "pronunciation_research"
    / "datasets"
    / "speechocean762"
    / "colab_bundle"
    / "task_a_training_scripts.tar.gz"
)


def main() -> None:
    files = [SCRIPTS_DIR / "task_a_models.py", SCRIPTS_DIR / "train_task_a_models.py"]
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f"Missing {f}")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for f in files:
            tf.add(f, arcname=f.name)
    tmp.replace(OUT_PATH)
    print(f"Created {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
