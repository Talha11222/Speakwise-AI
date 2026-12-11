"""
Unit tests for Step 1B: Dataset Validation & GECToR Tag Conversion.

Uses Python standard-library `unittest` (also auto-discovered by `pytest`) so it
runs directly inside `benchmarks/grammar_baseline/.venv` with the real installed
`gector` + `transformers` packages and requires zero additional dependencies.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.grammar_baseline.finetune.prepare_gector_tags import (
    DEFAULT_MODEL_DIR,
    DEFAULT_TEST_JSONL,
    DEFAULT_TRAIN_JSONL,
    DEFAULT_VOCAB_PATH,
    FinetuningRecord,
    START_TOKEN,
    TagStep,
    convert_dataset_to_gector_tags,
    convert_pair_to_gector_tags,
    detokenize_from_gector,
    load_finetuning_jsonl,
    load_gector_resources,
    reconstruct_from_steps,
    tokenize_for_gector,
    validate_finetuning_datasets,
)

_HAS_GECTOR_AND_TRANSFORMERS = (
    importlib.util.find_spec("gector") is not None
    and importlib.util.find_spec("transformers") is not None
)


class TestGectorTagConversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.resources = load_gector_resources(
            model_dir=DEFAULT_MODEL_DIR,
            vocab_path=DEFAULT_VOCAB_PATH,
            load_tokenizer=False,
        )

    def test_01_keep_and_error_free_control_sentence(self) -> None:
        res = convert_pair_to_gector_tags(
            "ctrl_1",
            "I'm gonna grab a quick coffee.",
            "I'm gonna grab a quick coffee.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertEqual(res.oov_tag_count, 0)
        self.assertEqual(len(res.steps), 1)
        self.assertEqual(res.steps[0].tokens[0], START_TOKEN)
        self.assertTrue(all(tag == "$KEEP" for tag in res.steps[0].tags))

    def test_02_delete_operation(self) -> None:
        res = convert_pair_to_gector_tags(
            "del_1",
            "I need to discuss about the plan.",
            "I need to discuss the plan.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertIn("$DELETE", res.steps[0].tags)
        self.assertEqual(res.reconstructed_text, "I need to discuss the plan.")

    def test_03_append_operation(self) -> None:
        res = convert_pair_to_gector_tags(
            "app_1",
            "He bought new umbrella.",
            "He bought a new umbrella.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertIn("$APPEND_a", res.steps[0].tags)
        self.assertEqual(res.reconstructed_text, "He bought a new umbrella.")

    def test_04_replace_operation(self) -> None:
        res = convert_pair_to_gector_tags(
            "rep_1",
            "She is good in tennis.",
            "She is good at tennis.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertIn("$REPLACE_at", res.steps[0].tags)
        self.assertEqual(res.reconstructed_text, "She is good at tennis.")

    def test_05_transform_and_merge_operations(self) -> None:
        # Verb transform
        verb_res = convert_pair_to_gector_tags(
            "tr_verb",
            "She go to school.",
            "She goes to school.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(verb_res.success)
        self.assertTrue(any(t.startswith("$TRANSFORM_VERB_") for t in verb_res.steps[0].tags))

        # Case transform
        case_res = convert_pair_to_gector_tags(
            "tr_case",
            "today is Monday.",
            "Today is Monday.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(case_res.success)
        self.assertIn("$TRANSFORM_CASE_CAPITAL", case_res.steps[0].tags)

        # Agreement plural & singular
        plur_res = convert_pair_to_gector_tags(
            "tr_plur",
            "I have two cat.",
            "I have two cats.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(plur_res.success)
        self.assertIn("$TRANSFORM_AGREEMENT_PLURAL", plur_res.steps[0].tags)

        sing_res = convert_pair_to_gector_tags(
            "tr_sing",
            "She gave me good advices.",
            "She gave me good advice.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(sing_res.success)
        self.assertIn("$TRANSFORM_AGREEMENT_SINGULAR", sing_res.steps[0].tags)

        # Merge space & merge hyphen
        merge_res = convert_pair_to_gector_tags(
            "tr_merge_space",
            "I saw some one outside.",
            "I saw someone outside.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(merge_res.success)
        self.assertIn("$MERGE_SPACE", merge_res.steps[0].tags)

        hyphen_res = convert_pair_to_gector_tags(
            "tr_merge_hyphen",
            "It is a well known fact.",
            "It is a well-known fact.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(hyphen_res.success)
        self.assertIn("$MERGE_HYPHEN", hyphen_res.steps[0].tags)

    def test_06_sentence_initial_insertion(self) -> None:
        res = convert_pair_to_gector_tags(
            "init_1",
            "think it is a good idea.",
            "I think it is a good idea.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertEqual(res.steps[0].tokens[0], START_TOKEN)
        self.assertEqual(res.steps[0].tags[0], "$APPEND_I")
        self.assertEqual(res.reconstructed_text, "I think it is a good idea.")

    def test_07_punctuation_changes(self) -> None:
        res = convert_pair_to_gector_tags(
            "punct_1",
            "Where are you going.",
            "Where are you going?",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertIn("$REPLACE_?", res.steps[0].tags)

        res_add = convert_pair_to_gector_tags(
            "punct_2",
            "Honestly I like this app.",
            "Honestly, I like this app.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res_add.success)
        self.assertIn("$APPEND_,", res_add.steps[0].tags)

    def test_08_contractions_conversion_and_preservation(self) -> None:
        res = convert_pair_to_gector_tags(
            "contr_1",
            "My brother don't like coffee.",
            "My brother doesn't like coffee.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertEqual(res.reconstructed_text, "My brother doesn't like coffee.")

        res2 = convert_pair_to_gector_tags(
            "contr_2",
            "The dog wagged it's tail.",
            "The dog wagged its tail.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res2.success)
        self.assertEqual(res2.reconstructed_text, "The dog wagged its tail.")

    def test_09_unicode_text_preservation(self) -> None:
        res = convert_pair_to_gector_tags(
            "uni_1",
            "There is two cafés near the plaza.",
            "There are two cafés near the plaza.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertTrue(res.success)
        self.assertTrue(res.reconstruction_exact_match)
        self.assertIn("cafés", res.reconstructed_text)

    def test_10_unsupported_transformation_and_oov_reporting(self) -> None:
        res = convert_pair_to_gector_tags(
            "unsup_1",
            "I bought a widget yesterday.",
            "I bought a xylophonium yesterday.",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertFalse(res.success)
        self.assertFalse(res.reconstruction_exact_match)
        self.assertIn("$REPLACE_xylophonium", res.unknown_tags)
        self.assertEqual(len(res.unsupported_transformations), 1)
        self.assertEqual(res.oov_tag_count, 1)
        self.assertIsNotNone(res.failure_reason)

        records = [
            FinetuningRecord(
                id="ok_1",
                source_text="She go home.",
                target_text="She goes home.",
                category="subject_verb_agreement",
                is_control=False,
                origin="manually_authored_synthetic",
                split="train",
            ),
            FinetuningRecord(
                id="bad_1",
                source_text="I saw a widget.",
                target_text="I saw a xylophonium.",
                category="conversational_mistake",
                is_control=False,
                origin="manually_authored_synthetic",
                split="train",
            ),
        ]
        lines, report, _ = convert_dataset_to_gector_tags(
            records,
            split="train",
            label2id=self.resources["label2id"],
            encode=self.resources["encode"],
            decode=self.resources["decode"],
        )
        self.assertEqual(report.successful_conversions, 1)
        self.assertEqual(report.failed_conversions, 1)
        self.assertEqual(report.oov_tag_count, 1)
        self.assertGreater(report.oov_tag_rate, 0.0)
        self.assertEqual(len(lines), 1)
        self.assertEqual(report.unknown_tags[0]["id"], "bad_1")

    def test_11_token_alignment_roundtrip(self) -> None:
        tokens = tokenize_for_gector("I'm looking for a quiet café, aren't you?")
        self.assertEqual(
            detokenize_from_gector(tokens),
            "I'm looking for a quiet café, aren't you?",
        )

    @unittest.skipUnless(_HAS_GECTOR_AND_TRANSFORMERS, "Requires gector and transformers")
    def test_12_subword_alignment_and_truncation_detection(self) -> None:
        resources_with_tok = load_gector_resources(
            model_dir=DEFAULT_MODEL_DIR,
            vocab_path=DEFAULT_VOCAB_PATH,
            load_tokenizer=True,
        )
        res_trunc = convert_pair_to_gector_tags(
            "trunc_1",
            "She go to university every morning by bus.",
            "She goes to university every morning by bus.",
            label2id=resources_with_tok["label2id"],
            encode=resources_with_tok["encode"],
            decode=resources_with_tok["decode"],
            tokenizer=resources_with_tok["tokenizer"],
            max_length=5,
        )
        self.assertFalse(res_trunc.success)
        self.assertEqual(len(res_trunc.alignment_issues), 1)
        self.assertIn("truncated", res_trunc.alignment_issues[0].lower())

    def test_13_reconstruction_mismatch_detection(self) -> None:
        wrong_step = TagStep(
            tokens=(START_TOKEN, "She", "go", "home", "."),
            tags=("$KEEP", "$KEEP", "$KEEP", "$KEEP", "$KEEP"),
        )
        reconstructed = reconstruct_from_steps(
            "She go home.",
            [wrong_step],
            self.resources["encode"],
            self.resources["decode"],
        )
        self.assertEqual(reconstructed, "She go home.")
        self.assertNotEqual(reconstructed, "She goes home.")

    def test_14_invalid_and_malformed_dataset_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_file = Path(tmp_dir) / "bad.jsonl"
            bad_file.write_text(
                "\n".join(
                    [
                        "{not valid json",
                        json.dumps({"id": "x1", "source_text": "Only partial fields"}),
                        json.dumps(
                            {
                                "id": "x2",
                                "source_text": "",
                                "target_text": "Non-empty.",
                                "category": "articles",
                                "is_control": False,
                                "origin": "manually_authored_synthetic",
                                "split": "train",
                            }
                        ),
                        json.dumps(
                            {
                                "id": "x3",
                                "source_text": "Valid source.",
                                "target_text": "Valid target.",
                                "category": "unknown_category",
                                "is_control": False,
                                "origin": "manually_authored_synthetic",
                                "split": "train",
                            }
                        ),
                        json.dumps(
                            {
                                "id": "x4",
                                "source_text": "Control mismatch.",
                                "target_text": "Control changed.",
                                "category": "conversational_control",
                                "is_control": True,
                                "origin": "manually_authored_synthetic",
                                "split": "train",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            records, errors = load_finetuning_jsonl(bad_file, expected_split="train")
            self.assertEqual(len(errors), 4)
            self.assertEqual(len(records), 1)
            validation = validate_finetuning_datasets(
                records,
                [],
                initial_errors=errors,
                expected_train_count=1,
                expected_test_count=0,
                expected_train_categories={},
            )
            self.assertFalse(validation.is_valid)
            self.assertEqual(len(validation.control_violations), 1)

    def test_15_duplicate_ids_and_train_test_leakage_detection(self) -> None:
        train = [
            FinetuningRecord(
                id="dup_1",
                source_text="She go to school every morning.",
                target_text="She goes to school every morning.",
                category="subject_verb_agreement",
                is_control=False,
                origin="manually_authored_synthetic",
                split="train",
            ),
            FinetuningRecord(
                id="trn_2",
                source_text="We went to the beach yesterday afternoon with friends.",
                target_text="We went to the beach yesterday afternoon with friends.",
                category="conversational_control",
                is_control=True,
                origin="manually_authored_synthetic",
                split="train",
            ),
        ]
        test = [
            FinetuningRecord(
                id="dup_1",
                source_text="She go to school every morning.",
                target_text="She goes to school every morning.",
                category="subject_verb_agreement",
                is_control=False,
                origin="manually_authored_synthetic",
                split="test",
            ),
            FinetuningRecord(
                id="tst_2",
                source_text="We went to the beach yesterday afternoon with my friends.",
                target_text="We went to the beach yesterday afternoon with my friends.",
                category="conversational_control",
                is_control=True,
                origin="manually_authored_synthetic",
                split="test",
            ),
        ]
        report = validate_finetuning_datasets(
            train,
            test,
            expected_train_count=2,
            expected_test_count=2,
            expected_train_categories={},
        )
        self.assertFalse(report.is_valid)
        self.assertEqual(len(report.duplicate_ids), 1)
        self.assertGreaterEqual(len(report.exact_train_test_overlaps), 1)
        self.assertGreaterEqual(len(report.near_duplicates), 1)

    def test_16_curated_100_dataset_validation_and_gector_loader(self) -> None:
        train_records, train_err = load_finetuning_jsonl(
            DEFAULT_TRAIN_JSONL, expected_split="train"
        )
        test_records, test_err = load_finetuning_jsonl(
            DEFAULT_TEST_JSONL, expected_split="test"
        )
        self.assertEqual(train_err, [])
        self.assertEqual(test_err, [])

        validation = validate_finetuning_datasets(train_records, test_records)
        self.assertTrue(validation.is_valid)
        self.assertEqual(validation.train_count, 80)
        self.assertEqual(validation.test_count, 20)
        self.assertEqual(validation.near_duplicates, [])

        if _HAS_GECTOR_AND_TRANSFORMERS:
            from gector.dataset import load_dataset

            resources = load_gector_resources(load_tokenizer=True)
            train_tags_path = DEFAULT_TRAIN_JSONL.parent / "gector_tags" / "train_80.gector.txt"
            test_tags_path = DEFAULT_TEST_JSONL.parent / "gector_tags" / "test_20.gector.txt"
            self.assertTrue(train_tags_path.exists())
            self.assertTrue(test_tags_path.exists())

            for tag_path in (train_tags_path, test_tags_path):
                ds = load_dataset(
                    str(tag_path),
                    tokenizer=resources["tokenizer"],
                    max_length=resources["max_length"],
                )
                ds.append_vocab(resources["label2id"], resources["d_label2id"])
                self.assertGreaterEqual(len(ds), 20)
                oov_id = resources["label2id"]["<OOV>"]
                for seq in ds.labels:
                    self.assertNotIn(oov_id, seq)
                sample = ds[0]
                self.assertEqual(
                    set(sample.keys()),
                    {"input_ids", "attention_mask", "d_labels", "labels", "word_masks"},
                )
                self.assertEqual(sample["input_ids"].shape[0], resources["max_length"])


if __name__ == "__main__":
    unittest.main()
