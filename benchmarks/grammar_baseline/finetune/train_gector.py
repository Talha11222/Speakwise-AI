"""
Isolated GECToR fine-tuning pipeline (Step 1C).

Supports two configurable training modes on top of `gotutiyan/gector-roberta-base-5k`:
  - `head_only`: freezes the RoBERTa backbone (`model.tune_bert(False)`), training
    only `label_proj_layer` and `d_proj_layer`.
  - `full`: unfreezes the RoBERTa backbone (`model.tune_bert(True)`) with a
    conservative learning rate, warmup, and gradient clipping.

Guarantees:
  - Strictly isolated under `benchmarks/grammar_baseline/`.
  - Never overwrites the original cached pretrained model directory.
  - Never reads or trains/validates on the held-out `test_20` dataset.
  - Builds a deterministic, category-stratified train/validation split solely from
    the 80-example training dataset so multi-step lines never leak across splits.
  - Saves checkpoints in `safetensors` format with config, tokenizer, and full
    provenance metadata (`finetune_metadata.json`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Optional, Sequence

_SCRIPT_DIR = Path(__file__).resolve().parent
_BENCHMARK_DIR = _SCRIPT_DIR.parent
_REPO_ROOT = _BENCHMARK_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.grammar_baseline.finetune.prepare_gector_tags import (
    DEFAULT_MODEL_DIR,
    DEFAULT_TRAIN_JSONL,
    DEFAULT_VOCAB_PATH,
    FinetuningRecord,
    convert_dataset_to_gector_tags,
    load_finetuning_jsonl,
    load_gector_resources,
)

logger = logging.getLogger("gector_finetune")

DEFAULT_BASE_MODEL_ID = "gotutiyan/gector-roberta-base-5k"
DEFAULT_BASE_MODEL_REVISION = "adaac6fb919431fb5a038b1e449055ae638613a4"
VALID_MODES = ("head_only", "full")


@dataclass
class TrainingConfig:
    experiment_name: str = "speakwise-gector-head-ft"
    mode: str = "head_only"
    base_model_id: str = DEFAULT_BASE_MODEL_ID
    base_model_revision: str = DEFAULT_BASE_MODEL_REVISION
    model_dir: str = str(DEFAULT_MODEL_DIR.relative_to(_REPO_ROOT)).replace("\\", "/")
    vocab_path: str = str(DEFAULT_VOCAB_PATH.relative_to(_REPO_ROOT)).replace("\\", "/")
    train_jsonl: str = str(DEFAULT_TRAIN_JSONL.relative_to(_REPO_ROOT)).replace("\\", "/")
    output_dir: str = "benchmarks/grammar_baseline/models/speakwise-gector-head-ft"
    local_files_only: bool = True
    val_ratio: float = 0.15
    seed: int = 42
    epochs: int = 5
    batch_size: int = 4
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    max_length: int = 80
    p_dropout: float = 0.1
    label_smoothing: float = 0.0
    save_safetensors: bool = True

    def validate(self, repo_root: Path = _REPO_ROOT) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got '{self.mode}'")
        if not (0.05 <= self.val_ratio <= 0.40):
            raise ValueError(f"val_ratio must be between 0.05 and 0.40, got {self.val_ratio}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}")
        if self.max_length < 16:
            raise ValueError(f"max_length must be >= 16, got {self.max_length}")

        # Safety guard: never allow overwriting the original pretrained model directory
        resolved_model = _resolve_path(self.model_dir, repo_root)
        resolved_output = _resolve_path(self.output_dir, repo_root)
        resolved_default_pretrained = DEFAULT_MODEL_DIR.resolve()
        if resolved_output == resolved_model or resolved_output == resolved_default_pretrained:
            raise ValueError(
                f"Refusing to overwrite pretrained model directory: {resolved_output}"
            )

        # Safety guard: never allow pointing training input to held-out test set
        train_name = Path(self.train_jsonl).name.lower()
        if "test_" in train_name or train_name.startswith("test"):
            raise ValueError(
                f"Refusing to train or validate on held-out test dataset: {self.train_jsonl}"
            )

    @classmethod
    def from_json_file(cls, path: Path) -> "TrainingConfig":
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        valid_keys = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(raw.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown config fields in {path}: {unknown}")
        return cls(**raw)


def _resolve_path(raw_path: str, repo_root: Path = _REPO_ROOT) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    return (repo_root / p).resolve()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def stratified_train_val_split(
    records: Sequence[FinetuningRecord],
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[FinetuningRecord], list[FinetuningRecord]]:
    """
    Deterministically splits training examples into `(train_subset, val_subset)`
    stratified by `category`, ensuring at least 1 validation example per category
    that has >= 2 records and zero overlap between train and validation IDs.
    """
    if len(records) < 4:
        raise ValueError("Need at least 4 training records to form a train/val split.")

    rng = random.Random(seed)
    by_cat: dict[str, list[FinetuningRecord]] = defaultdict(list)
    for rec in records:
        if rec.split != "train":
            raise ValueError(
                f"Refusing non-train record '{rec.id}' (split='{rec.split}') in training split."
            )
        by_cat[rec.category].append(rec)

    train_split: list[FinetuningRecord] = []
    val_split: list[FinetuningRecord] = []
    target_val_total = max(1, round(len(records) * val_ratio))

    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        if len(bucket) >= 2:
            n_val = max(1, round(len(bucket) * val_ratio))
            n_val = min(n_val, len(bucket) - 1)
        else:
            n_val = 0
        val_split.extend(bucket[:n_val])
        train_split.extend(bucket[n_val:])

    # Keep exact ordering deterministic
    rng.shuffle(train_split)
    rng.shuffle(val_split)

    # Guarantee non-empty val and train
    if not val_split and len(train_split) > 1:
        val_split.append(train_split.pop())

    logger.info(
        "Stratified train/val split (seed=%d, target_val≈%d): train=%d, val=%d",
        seed,
        target_val_total,
        len(train_split),
        len(val_split),
    )
    return train_split, val_split


def build_gector_datasets_from_records(
    train_records: Sequence[FinetuningRecord],
    val_records: Sequence[FinetuningRecord],
    *,
    label2id: dict[str, int],
    d_label2id: dict[str, int],
    encode: dict[str, str],
    decode: dict[str, str],
    tokenizer: Any,
    max_length: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """
    Converts train and validation records into GECToR tag format in memory (via
    temporary files for `gector.dataset.load_dataset`) and validates zero `<OOV>`
    tags and exact reconstruction before returning `(train_ds, val_ds, stats)`.
    """
    from gector.dataset import load_dataset

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_tag_file = tmp_path / "train_split.gector.txt"
        val_tag_file = tmp_path / "val_split.gector.txt"

        _, train_conv, _ = convert_dataset_to_gector_tags(
            train_records,
            split="train",
            label2id=label2id,
            encode=encode,
            decode=decode,
            tokenizer=tokenizer,
            max_length=max_length,
            output_path=train_tag_file,
        )
        _, val_conv, _ = convert_dataset_to_gector_tags(
            val_records,
            split="train_val",
            label2id=label2id,
            encode=encode,
            decode=decode,
            tokenizer=tokenizer,
            max_length=max_length,
            output_path=val_tag_file,
        )

        if train_conv.failed_conversions > 0 or val_conv.failed_conversions > 0:
            raise RuntimeError(
                f"Tag conversion failed (train_failed={train_conv.failed_conversions}, "
                f"val_failed={val_conv.failed_conversions}). Refusing to train on incomplete tags."
            )

        train_ds = load_dataset(str(train_tag_file), tokenizer=tokenizer, max_length=max_length)
        val_ds = load_dataset(str(val_tag_file), tokenizer=tokenizer, max_length=max_length)
        train_ds.append_vocab(label2id, d_label2id)
        val_ds.append_vocab(label2id, d_label2id)

    stats = {
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "train_tag_lines": len(train_ds),
        "val_tag_lines": len(val_ds),
        "train_oov_rate": train_conv.oov_tag_rate,
        "val_oov_rate": val_conv.oov_tag_rate,
    }
    return train_ds, val_ds, stats


def _enforce_hf_offline_mode(local_files_only: bool) -> None:
    if not local_files_only:
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import huggingface_hub.constants as hf_const

        hf_const.HF_HUB_OFFLINE = True
    except ImportError:
        pass


def load_pretrained_gector_for_training(
    config: TrainingConfig,
    *,
    repo_root: Path = _REPO_ROOT,
) -> tuple[Any, Any, Any]:
    """
    Loads `GECToR` and `AutoTokenizer` onto CUDA if available else CPU, configures
    `tune_bert(False)` for `head_only` or `tune_bert(True)` for `full`, and
    applies configured `p_dropout` and `label_smoothing`.
    """
    _enforce_hf_offline_mode(config.local_files_only)

    import torch
    from transformers import AutoTokenizer
    from gector import GECToR

    model_source = str(_resolve_path(config.model_dir, repo_root))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        local_files_only=config.local_files_only,
    )
    model = GECToR.from_pretrained(
        model_source,
        local_files_only=config.local_files_only,
        low_cpu_mem_usage=False,
    )
    model.config.p_dropout = float(config.p_dropout)
    model.dropout.p = float(config.p_dropout)
    model.config.label_smoothing = float(config.label_smoothing)
    model.loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=float(config.label_smoothing))

    model.tune_bert(config.mode == "full")
    model.to(device)
    return model, tokenizer, device


def count_parameters(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def evaluate_epoch(
    model: Any,
    dataloader: Any,
    device: Any,
) -> dict[str, float]:
    import torch

    model.eval()
    total_loss = 0.0
    total_loss_d = 0.0
    total_loss_labels = 0.0
    total_acc = 0.0
    total_acc_d = 0.0
    batches = 0

    with torch.no_grad():
        for batch in dataloader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                # Clone labels/d_labels because GECToR.forward() mutates PAD -> -100 in-place
                labels=batch["labels"].clone().to(device),
                d_labels=batch["d_labels"].clone().to(device),
                word_masks=batch["word_masks"].to(device),
            )
            total_loss += float(outputs.loss.item())
            total_loss_d += float(outputs.loss_d.item())
            total_loss_labels += float(outputs.loss_labels.item())
            total_acc += float(outputs.accuracy.item())
            total_acc_d += float(outputs.accuracy_d.item())
            batches += 1

    denom = max(1, batches)
    return {
        "loss": round(total_loss / denom, 6),
        "loss_d": round(total_loss_d / denom, 6),
        "loss_labels": round(total_loss_labels / denom, 6),
        "accuracy": round(total_acc / denom, 6),
        "accuracy_d": round(total_acc_d / denom, 6),
        "batches": batches,
    }


def save_gector_checkpoint(
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    *,
    config: TrainingConfig,
    metadata: dict[str, Any],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        str(output_dir),
        safe_serialization=config.save_safetensors,
    )
    tokenizer.save_pretrained(str(output_dir))

    meta_payload = {
        "experiment_name": config.experiment_name,
        "mode": config.mode,
        "base_model_id": config.base_model_id,
        "base_model_revision": config.base_model_revision,
        "seed": config.seed,
        "training_config": asdict(config),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        **metadata,
    }
    meta_path = output_dir / "finetune_metadata.json"
    with meta_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta_payload, handle, indent=2)
    return output_dir


def verify_checkpoint_reload(
    checkpoint_dir: Path,
    *,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """
    Verifies that a saved checkpoint directory contains weights, config, tokenizer,
    and metadata, and reloads cleanly via `GECToR.from_pretrained` + `AutoTokenizer`.
    """
    _enforce_hf_offline_mode(local_files_only)

    from transformers import AutoTokenizer
    from gector import GECToR

    required_files = ["config.json", "finetune_metadata.json"]
    missing = [f for f in required_files if not (checkpoint_dir / f).exists()]
    has_weights = (checkpoint_dir / "model.safetensors").exists() or (
        checkpoint_dir / "pytorch_model.bin"
    ).exists()
    if missing or not has_weights:
        raise FileNotFoundError(
            f"Incomplete checkpoint at {checkpoint_dir}: missing={missing}, has_weights={has_weights}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_dir), local_files_only=local_files_only
    )
    model = GECToR.from_pretrained(
        str(checkpoint_dir), local_files_only=local_files_only, low_cpu_mem_usage=False
    )
    model.eval()
    with (checkpoint_dir / "finetune_metadata.json").open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    return {
        "checkpoint_dir": str(checkpoint_dir),
        "has_safetensors": (checkpoint_dir / "model.safetensors").exists(),
        "num_labels": int(model.config.num_labels),
        "model_id": str(model.config.model_id),
        "tokenizer_vocab_size": int(len(tokenizer)),
        "metadata_mode": meta.get("mode"),
        "base_model_id": meta.get("base_model_id"),
    }


def run_forward_compatibility_check(
    config: TrainingConfig,
    *,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """
    Non-training forward/loss compatibility check:
    Loads the model and tokenizer, builds the stratified train/val GECToRDatasets,
    runs a single `torch.no_grad()` forward pass on one batch (ZERO weight updates),
    and verifies all losses and accuracies are finite.
    """
    import torch
    from torch.utils.data import DataLoader

    config.validate(repo_root=repo_root)
    set_deterministic_seed(config.seed)

    train_jsonl_path = _resolve_path(config.train_jsonl, repo_root)
    records, errors = load_finetuning_jsonl(train_jsonl_path, expected_split="train")
    if errors:
        raise ValueError(f"Invalid records in {train_jsonl_path}: {errors}")

    train_recs, val_recs = stratified_train_val_split(
        records, val_ratio=config.val_ratio, seed=config.seed
    )
    resources = load_gector_resources(
        model_dir=_resolve_path(config.model_dir, repo_root),
        vocab_path=_resolve_path(config.vocab_path, repo_root),
        load_tokenizer=False,
    )
    model, tokenizer, device = load_pretrained_gector_for_training(config, repo_root=repo_root)
    trainable_params, total_params = count_parameters(model)

    train_ds, val_ds, ds_stats = build_gector_datasets_from_records(
        train_recs,
        val_recs,
        label2id=resources["label2id"],
        d_label2id=resources["d_label2id"],
        encode=resources["encode"],
        decode=resources["decode"],
        tokenizer=tokenizer,
        max_length=config.max_length,
    )

    loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=False)
    first_batch = next(iter(loader))
    model.eval()
    with torch.no_grad():
        outputs = model(
            input_ids=first_batch["input_ids"].to(device),
            attention_mask=first_batch["attention_mask"].to(device),
            labels=first_batch["labels"].clone().to(device),
            d_labels=first_batch["d_labels"].clone().to(device),
            word_masks=first_batch["word_masks"].to(device),
        )

    loss_val = float(outputs.loss.item())
    loss_d_val = float(outputs.loss_d.item())
    loss_l_val = float(outputs.loss_labels.item())
    acc_val = float(outputs.accuracy.item())
    acc_d_val = float(outputs.accuracy_d.item())
    if not all(math.isfinite(v) for v in (loss_val, loss_d_val, loss_l_val, acc_val, acc_d_val)):
        raise RuntimeError("Non-finite loss or accuracy detected during forward check.")

    return {
        "mode": config.mode,
        "device": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_ratio": round(trainable_params / max(1, total_params), 6),
        "dataset_stats": ds_stats,
        "first_batch_check": {
            "batch_size": int(first_batch["input_ids"].shape[0]),
            "seq_len": int(first_batch["input_ids"].shape[1]),
            "loss": round(loss_val, 6),
            "loss_d": round(loss_d_val, 6),
            "loss_labels": round(loss_l_val, 6),
            "accuracy": round(acc_val, 6),
            "accuracy_d": round(acc_d_val, 6),
        },
        "weights_modified": False,
    }


def train_gector(
    config: TrainingConfig,
    *,
    repo_root: Path = _REPO_ROOT,
) -> dict[str, Any]:
    """
    Runs full fine-tuning (Mode A `head_only` or Mode B `full`) on the stratified
    training subset, selects best checkpoint by validation loss, and exports a
    Hugging Face-compatible `safetensors` checkpoint directory.
    """
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    config.validate(repo_root=repo_root)
    set_deterministic_seed(config.seed)

    train_jsonl_path = _resolve_path(config.train_jsonl, repo_root)
    output_dir = _resolve_path(config.output_dir, repo_root)
    records, errors = load_finetuning_jsonl(train_jsonl_path, expected_split="train")
    if errors:
        raise ValueError(f"Invalid training records: {errors}")

    train_recs, val_recs = stratified_train_val_split(
        records, val_ratio=config.val_ratio, seed=config.seed
    )
    resources = load_gector_resources(
        model_dir=_resolve_path(config.model_dir, repo_root),
        vocab_path=_resolve_path(config.vocab_path, repo_root),
        load_tokenizer=False,
    )
    model, tokenizer, device = load_pretrained_gector_for_training(config, repo_root=repo_root)
    trainable_params, total_params = count_parameters(model)

    train_ds, val_ds, ds_stats = build_gector_datasets_from_records(
        train_recs,
        val_recs,
        label2id=resources["label2id"],
        d_label2id=resources["d_label2id"],
        encode=resources["encode"],
        decode=resources["decode"],
        tokenizer=tokenizer,
        max_length=config.max_length,
    )

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    trainable_tensors = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_tensors,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_steps = max(1, len(train_loader) * config.epochs)
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    logger.info(
        "Starting GECToR fine-tuning | experiment=%s mode=%s device=%s trainable=%d/%d epochs=%d lr=%g",
        config.experiment_name,
        config.mode,
        device,
        trainable_params,
        total_params,
        config.epochs,
        config.learning_rate,
    )

    baseline_val = evaluate_epoch(model, val_loader, device)
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []
    interrupted = False

    try:
        for epoch in range(1, config.epochs + 1):
            model.train()
            tr_loss = 0.0
            tr_loss_d = 0.0
            tr_loss_l = 0.0
            tr_acc = 0.0
            tr_acc_d = 0.0
            steps = 0

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].clone().to(device),
                    d_labels=batch["d_labels"].clone().to(device),
                    word_masks=batch["word_masks"].to(device),
                )
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_tensors, config.max_grad_norm)
                optimizer.step()
                scheduler.step()

                tr_loss += float(loss.item())
                tr_loss_d += float(outputs.loss_d.item())
                tr_loss_l += float(outputs.loss_labels.item())
                tr_acc += float(outputs.accuracy.item())
                tr_acc_d += float(outputs.accuracy_d.item())
                steps += 1

            train_metrics = {
                "loss": round(tr_loss / max(1, steps), 6),
                "loss_d": round(tr_loss_d / max(1, steps), 6),
                "loss_labels": round(tr_loss_l / max(1, steps), 6),
                "accuracy": round(tr_acc / max(1, steps), 6),
                "accuracy_d": round(tr_acc_d / max(1, steps), 6),
            }
            val_metrics = evaluate_epoch(model, val_loader, device)

            epoch_record = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "lr": float(scheduler.get_last_lr()[0]),
            }
            history.append(epoch_record)
            logger.info(
                "Epoch %d/%d | train_loss=%.4f val_loss=%.4f val_acc=%.4f val_acc_d=%.4f",
                epoch,
                config.epochs,
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["accuracy"],
                val_metrics["accuracy_d"],
            )

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                save_gector_checkpoint(
                    model,
                    tokenizer,
                    output_dir,
                    config=config,
                    metadata={
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "baseline_val": baseline_val,
                        "dataset_stats": ds_stats,
                        "trainable_params": trainable_params,
                        "total_params": total_params,
                        "device": str(device),
                        "interrupted": False,
                        "epoch_history": history,
                    },
                )
    except KeyboardInterrupt:
        interrupted = True
        logger.warning("Training interrupted by user at epoch %d.", len(history) + 1)
        if best_epoch == 0:
            save_gector_checkpoint(
                model,
                tokenizer,
                output_dir,
                config=config,
                metadata={
                    "best_epoch": len(history),
                    "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
                    "baseline_val": baseline_val,
                    "dataset_stats": ds_stats,
                    "trainable_params": trainable_params,
                    "total_params": total_params,
                    "device": str(device),
                    "interrupted": True,
                    "epoch_history": history,
                },
            )

    summary = {
        "experiment_name": config.experiment_name,
        "mode": config.mode,
        "output_dir": str(output_dir),
        "device": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "dataset_stats": ds_stats,
        "baseline_val": baseline_val,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "interrupted": interrupted,
        "epoch_history": history,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "training_summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Isolated GECToR fine-tuning pipeline (Step 1C).")
    parser.add_argument("--config", type=Path, required=True, help="Path to JSON training config.")
    parser.add_argument("--mode", choices=VALID_MODES, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--dry-run-forward",
        action="store_true",
        help="Run a non-training forward/loss compatibility check without modifying weights.",
    )
    args = parser.parse_args(argv)

    cfg = TrainingConfig.from_json_file(args.config)
    if args.mode is not None:
        cfg.mode = args.mode
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.seed is not None:
        cfg.seed = args.seed
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir

    if args.dry_run_forward:
        result = run_forward_compatibility_check(cfg)
        print(json.dumps(result, indent=2))
        return 0

    summary = train_gector(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
