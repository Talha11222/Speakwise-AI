"""
Unit and compatibility tests for Step 1C: Isolated GECToR Fine-Tuning Infrastructure.

Verifies:
  - TrainingConfig loading, validation, and safety guards (no pretrained overwrite,
    no held-out test_20 leakage).
  - Deterministic stratified train/val split strictly from `train_80.jsonl`.
  - Model comparison metrics (`compare_models.py`) on `test_20.jsonl` & `synthetic_functional_eval.jsonl`.
  - Real non-training forward/loss compatibility check for Mode A (`head_only`)
    and Mode B (`full`) on the cached `gotutiyan/gector-roberta-base-5k` model.
  - Real `safetensors` checkpoint export + offline reload verification in a
    temporary directory (never modifies cached pretrained weights).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.grammar_baseline.finetune.compare_models import (
    EvalItem,
    compute_f_beta,
    evaluate_predictor_on_items,
    load_eval_items_from_regression45,
    load_eval_items_from_test20,
)
from benchmarks.grammar_baseline.finetune.prepare_gector_tags import (
    DEFAULT_TRAIN_JSONL,
    load_finetuning_jsonl,
)
from benchmarks.grammar_baseline.finetune.train_gector import (
    TrainingConfig,
    count_parameters,
    load_pretrained_gector_for_training,
    run_forward_compatibility_check,
    save_gector_checkpoint,
    stratified_train_val_split,
    verify_checkpoint_reload,
)

_FINETUNE_DIR = _REPO_ROOT / "benchmarks" / "grammar_baseline" / "finetune"
_HEAD_CFG_PATH = _FINETUNE_DIR / "train_config_head.json"
_FULL_CFG_PATH = _FINETUNE_DIR / "train_config_full.json"

_HAS_ML_STACK = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
    and importlib.util.find_spec("gector") is not None
)


class TestGectorFinetuneInfrastructure(unittest.TestCase):
    def test_01_configs_load_and_validate(self) -> None:
        head_cfg = TrainingConfig.from_json_file(_HEAD_CFG_PATH)
        full_cfg = TrainingConfig.from_json_file(_FULL_CFG_PATH)

        head_cfg.validate()
        full_cfg.validate()

        self.assertEqual(head_cfg.mode, "head_only")
        self.assertEqual(full_cfg.mode, "full")
        self.assertLess(full_cfg.learning_rate, head_cfg.learning_rate)
        self.assertNotEqual(head_cfg.output_dir, full_cfg.output_dir)

    def test_02_safety_guards_prevent_pretrained_overwrite_and_test_leakage(self) -> None:
        cfg_overwrite = TrainingConfig(
            output_dir="benchmarks/grammar_baseline/models/gector-roberta-base-5k"
        )
        with self.assertRaises(ValueError):
            cfg_overwrite.validate()

        cfg_test_leak = TrainingConfig(
            train_jsonl="benchmarks/grammar_baseline/data/finetuning/test_20.jsonl"
        )
        with self.assertRaises(ValueError):
            cfg_test_leak.validate()

    def test_03_stratified_train_val_split_is_deterministic_and_disjoint(self) -> None:
        records, errors = load_finetuning_jsonl(DEFAULT_TRAIN_JSONL, expected_split="train")
        self.assertEqual(errors, [])
        self.assertEqual(len(records), 80)

        trn_a, val_a = stratified_train_val_split(records, val_ratio=0.15, seed=42)
        trn_b, val_b = stratified_train_val_split(records, val_ratio=0.15, seed=42)

        self.assertEqual([r.id for r in trn_a], [r.id for r in trn_b])
        self.assertEqual([r.id for r in val_a], [r.id for r in val_b])
        self.assertEqual(len(trn_a) + len(val_a), 80)
        self.assertTrue(set(r.id for r in trn_a).isdisjoint(r.id for r in val_a))
        self.assertGreaterEqual(len(val_a), 9)  # at least 1 per category
        self.assertTrue(all(r.split == "train" for r in trn_a + val_a))

    def test_04_comparison_dataset_loaders_and_metrics(self) -> None:
        test20 = load_eval_items_from_test20()
        reg45 = load_eval_items_from_regression45()
        self.assertEqual(len(test20), 20)
        self.assertEqual(len(reg45), 45)

        items = [
            EvalItem("e1", "She go home.", "She goes home.", "subject_verb_agreement", False),
            EvalItem("e2", "I'm gonna cook.", "I'm gonna cook.", "conversational_control", True),
            EvalItem("e3", "We didn't go.", "We didn't go.", "conversational_control", True),
        ]
        # Perfect predictor
        perfect = evaluate_predictor_on_items(
            lambda s: "She goes home." if s == "She go home." else s,
            items,
        )
        self.assertEqual(perfect["exact_match_all"], 3)
        self.assertEqual(perfect["precision"], 1.0)
        self.assertEqual(perfect["recall"], 1.0)
        self.assertEqual(perfect["f0_5"], 1.0)
        self.assertEqual(perfect["control_false_positive_rate"], 0.0)
        self.assertEqual(perfect["negation_preservation_rate"], 1.0)

        # Over-correcting predictor flips a control and negation
        noisy = evaluate_predictor_on_items(
            lambda s: "We did go." if s == "We didn't go." else s,
            items,
        )
        self.assertEqual(noisy["control_false_positives"], 1)
        self.assertEqual(noisy["control_false_positive_rate"], 0.5)
        self.assertLess(noisy["negation_preservation_rate"], 1.0)
        self.assertAlmostEqual(compute_f_beta(1.0, 0.5, beta=0.5), 0.833333, places=5)

    @unittest.skipUnless(_HAS_ML_STACK, "Requires torch, transformers, and gector")
    def test_05_non_training_forward_check_head_and_full_and_checkpoint_reload(self) -> None:
        # Mode A: head_only (backbone frozen)
        head_cfg = TrainingConfig.from_json_file(_HEAD_CFG_PATH)
        head_res = run_forward_compatibility_check(head_cfg)
        self.assertEqual(head_res["mode"], "head_only")
        self.assertFalse(head_res["weights_modified"])
        self.assertLess(head_res["trainable_ratio"], 0.05)
        self.assertGreater(head_res["first_batch_check"]["loss"], 0.0)
        self.assertEqual(head_res["dataset_stats"]["train_oov_rate"], 0.0)
        self.assertEqual(head_res["dataset_stats"]["val_oov_rate"], 0.0)

        # Mode B: full (backbone unfrozen) + checkpoint save/reload check in temp dir
        full_cfg = TrainingConfig.from_json_file(_FULL_CFG_PATH)
        model, tokenizer, _ = load_pretrained_gector_for_training(full_cfg)
        trainable, total = count_parameters(model)
        self.assertEqual(trainable, total)

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_dir = Path(tmp_dir) / "test_export_ckpt"
            save_gector_checkpoint(
                model,
                tokenizer,
                ckpt_dir,
                config=full_cfg,
                metadata={"best_epoch": 0, "best_val_loss": None, "verification_only": True},
            )
            reloaded = verify_checkpoint_reload(ckpt_dir, local_files_only=True)
            self.assertTrue(reloaded["has_safetensors"])
            self.assertEqual(reloaded["num_labels"], 5002)
            self.assertEqual(reloaded["model_id"], "roberta-base")
            self.assertEqual(reloaded["metadata_mode"], "full")


if __name__ == "__main__":
    unittest.main()
