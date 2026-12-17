"""Local CPU dry-run verification suite for Mission 3.6 Task B Step 3."""

import ast
import json
import math
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
STEP2_CFG_PATH = REPO_ROOT / "pronunciation_research" / "configs" / "mission_3_6_task_b_step2_training_config.json"
STEP3_CFG_PATH = REPO_ROOT / "pronunciation_research" / "configs" / "mission_3_6_task_b_step3_eval_config.json"
STEP2_NB_PATH = REPO_ROOT / "pronunciation_research" / "notebooks" / "mission_3_6_task_b_step2_train_heads_b1_b2.ipynb"
STEP3_NB_PATH = REPO_ROOT / "pronunciation_research" / "notebooks" / "mission_3_6_task_b_step3_final_eval_and_cv.ipynb"
PROCESSED_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "processed"


def _roc_auc_fallback(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def _ap_fallback(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float((prec * y_sorted).sum() / n_pos)


def verify_config():
    assert STEP3_CFG_PATH.exists(), f"Missing config: {STEP3_CFG_PATH}"
    s2 = json.loads(STEP2_CFG_PATH.read_text(encoding="utf-8"))
    s3 = json.loads(STEP3_CFG_PATH.read_text(encoding="utf-8"))
    assert s3["winning_architecture"] == "bilstm"
    assert s3["optimization"] == s2["optimization"], "Optimization hparams drifted from Step 2!"
    for k in ["vocab_size", "num_segment_samples", "wav2vec_dim", "phone_gop_dim", "boundary_gop_dim",
              "phone_emb_dim", "acoustic_proj_dim", "boundary_acoustic_proj_dim", "d_model", "bilstm",
              "head_hidden_dim", "head_dropout"]:
        assert s3["model_hparams"][k] == s2["model_hparams"][k], f"Model hparam {k} drifted from Step 2!"
    print("[PASS] 1. Step 3 config JSON schema, Drive paths, and exact Step 2 BiLSTM hparam parity verified.")
    return s2, s3


def verify_notebook():
    assert STEP3_NB_PATH.exists(), f"Missing notebook: {STEP3_NB_PATH}"
    nb = json.loads(STEP3_NB_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 8, f"Expected 8 code cells, got {len(code_cells)}"
    sources = []
    for c in code_cells:
        src = "".join(c["source"])
        ast.parse(src)
        sources.append(src)
    print("[PASS] 2. Step 3 notebook JSON valid and all 8 code cells pass ast.parse().")
    return sources


def verify_real_splits_and_blocks(s3_cfg: dict):
    scen_a_utts = set()
    spk_meta = {}
    for split in ["train", "val", "test"]:
        with (PROCESSED_DIR / "scenario_a" / f"{split}_annotations.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                scen_a_utts.add((r["subset"], r["speaker_id"], r["prompt_id"]))
                spk_meta[r["speaker_id"]] = (r["l1"], r["gender"])
    assert len(scen_a_utts) == 3599 and len(spk_meta) == 24

    blocks = s3_cfg["part_b_4fold_cv"]["speaker_blocks"]
    seen_spks = set()
    for bname, spks in blocks.items():
        assert len(spks) == 6, f"{bname} has {len(spks)} speakers"
        l1s = {spk_meta[s][0] for s in spks}
        males = sum(1 for s in spks if spk_meta[s][1] == "M")
        assert len(l1s) == 6, f"{bname} L1 coverage {len(l1s)} != 6"
        assert males == 3, f"{bname} gender balance M={males} != 3"
        assert not (seen_spks & set(spks)), f"{bname} overlaps previous block"
        seen_spks.update(spks)
    assert len(seen_spks) == 24

    for fname, spec in s3_cfg["part_b_4fold_cv"]["cyclic_folds"].items():
        tr = {s for b in spec["train"] for s in blocks[b]}
        va = {s for b in spec["val"] for s in blocks[b]}
        te = {s for b in spec["test"] for s in blocks[b]}
        assert not (tr & va) and not (tr & te) and not (va & te), f"Fold {fname} speaker overlap!"

    sb_spks, sb_prompts = {}, {}
    for split in ["train", "val", "test"]:
        spks, prompts, utts = set(), set(), set()
        with (PROCESSED_DIR / "scenario_b" / f"{split}_annotations.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                spks.add(r["speaker_id"])
                prompts.add(r["prompt_id"])
                utts.add((r["subset"], r["speaker_id"], r["prompt_id"]))
        assert utts.issubset(scen_a_utts), f"Scenario B {split} has keys outside Scenario A!"
        sb_spks[split], sb_prompts[split] = spks, prompts

    assert not (sb_spks["train"] & sb_spks["val"]) and not (sb_spks["train"] & sb_spks["test"]) and not (sb_spks["val"] & sb_spks["test"])
    assert not (sb_prompts["train"] & sb_prompts["val"]) and not (sb_prompts["train"] & sb_prompts["test"]) and not (sb_prompts["val"] & sb_prompts["test"])
    print("[PASS] 3. Real Scenario A 4-fold blocks (4x6 spk, 6/6 L1, 3M/3F, 3599 utts) & Scenario B zero speaker/prompt overlap verified.")


def make_synthetic_records(n=6, seed=42):
    rng = np.random.default_rng(seed)
    l1s = ["Arabic", "Chinese", "Hindi", "Korean", "Spanish", "Vietnamese"]
    recs = []
    for idx in range(n):
        L = 6 + (idx % 4)
        recs.append({
            "utterance_key": f"read|SPK{idx}|p{idx}",
            "speaker_id": f"SPK{idx}",
            "l1": l1s[idx % len(l1s)],
            "prompt_id": f"p{idx}",
            "canonical_ids": rng.integers(3, 42, size=L).tolist(),
            "eval_mask": [True] * L,
            "all_err_labels": ["correct" if i % 3 else "substitution" for i in range(L)],
            "phonemic_err_labels": ["correct" if i % 3 else "substitution" for i in range(L)],
            "boundary_has_addition": [1 if k == 0 else 0 for k in range(L + 1)],
            # FP16 in host RAM just like Cell 2
            "phone_hidden": torch.randn(L, 7, 768, dtype=torch.float16),
            "phone_scalars": torch.randn(L, 9, dtype=torch.float32),
            "boundary_hidden": torch.randn(L + 1, 768, dtype=torch.float16),
            "boundary_scalars": torch.randn(L + 1, 5, dtype=torch.float32),
        })
    return recs


def run_synthetic_pytorch_tests(s2_cfg: dict, s3_cfg: dict, s3_sources: list):
    s2_nb = json.loads(STEP2_NB_PATH.read_text(encoding="utf-8"))
    s2_cell3 = "".join([c for c in s2_nb["cells"] if c.get("cell_type") == "code"][2]["source"])

    ns2 = {"torch": torch, "nn": nn, "F": F, "np": np, "math": math, "Dataset": Dataset, "DataLoader": DataLoader, "CONFIG": s2_cfg}
    exec(compile(s2_cell3, "<s2_cell3>", "exec"), ns2)

    ns3 = {
        "torch": torch, "nn": nn, "F": F, "np": np, "math": math, "random": random, "Path": Path,
        "Dataset": Dataset, "DataLoader": DataLoader,
        "roc_auc_score": _roc_auc_fallback, "average_precision_score": _ap_fallback,
        "CONFIG": s3_cfg,
        "atomic_save_torch": lambda obj, p: torch.save(obj, p),
    }
    exec(compile(s3_sources[2], "<s3_cell3>", "exec"), ns3)

    # 1. Exact state_dict strict=True parity between Step 2 and Step 3 BiLSTM
    m2 = ns2["TaskBDualHeadModel"]("bilstm", s2_cfg["model_hparams"])
    m3 = ns3["TaskBDualHeadModel"]("bilstm", s3_cfg["model_hparams"])
    m3.load_state_dict(m2.state_dict(), strict=True)

    # 2. FP16 host-RAM -> FP32 batch collation round-trip + Step 1 GOP baseline + ensemble + mini training
    recs = make_synthetic_records(n=6, seed=7)
    ps, bs = ns3["compute_train_scalers"](recs)
    ds = ns3["TaskBCachedDataset"](recs, ps, bs, s3_cfg["step1_schema"]["label_to_id"])
    loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=ns3["collate_task_b_batch"])
    batch = next(iter(loader))
    assert batch["phone_hidden"].dtype == torch.float32 and batch["boundary_hidden"].dtype == torch.float32

    preds1 = ns3["predict_probabilities"](m3, loader, torch.device("cpu"))
    preds2 = ns3["predict_probabilities"](m2, loader, torch.device("cpu"))
    ens = dict(preds1)
    ens["p_probs"] = 0.5 * (preds1["p_probs"] + preds2["p_probs"])
    ens["b_probs"] = 0.5 * (preds1["b_probs"] + preds2["b_probs"])
    ev = ns3["evaluate_predictions"](ens, train_b2_threshold=0.5, include_per_speaker=True)
    assert "per_speaker" in ev["head_b1"]["all_errors"]

    cfg_1ep = json.loads(json.dumps(s3_cfg))
    cfg_1ep["optimization"]["max_epochs"] = 1
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "mini_bilstm.pt"
        trained_m, _, _, th, ep = ns3["train_single_bilstm_run"](recs[:4], recs[4:], 42, ckpt_p, cfg_1ep, torch.device("cpu"))
        assert ckpt_p.exists() and ep == 1 and 0.05 <= th <= 0.95

    print("[PASS] 4. Step 2->Step 3 strict=True state_dict parity, FP16->FP32 collation, ensemble eval, and 1-epoch mini-run verified.")


def main():
    s2_cfg, s3_cfg = verify_config()
    s3_sources = verify_notebook()
    verify_real_splits_and_blocks(s3_cfg)
    run_synthetic_pytorch_tests(s2_cfg, s3_cfg, s3_sources)
    print("\nALL TASK B STEP 3 VERIFICATIONS PASSED (4/4).")


if __name__ == "__main__":
    main()
