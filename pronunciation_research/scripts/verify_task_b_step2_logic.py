"""Local CPU dry-run verification suite for Mission 3.6 Task B Step 2."""

import ast
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "pronunciation_research" / "configs" / "mission_3_6_task_b_step2_training_config.json"
NOTEBOOK_PATH = REPO_ROOT / "pronunciation_research" / "notebooks" / "mission_3_6_task_b_step2_train_heads_b1_b2.ipynb"
STEP1_NOTEBOOK_PATH = REPO_ROOT / "pronunciation_research" / "notebooks" / "mission_3_6_task_b_step1_alignment_and_gop_baseline.ipynb"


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
    assert CONFIG_PATH.exists(), f"Missing config: {CONFIG_PATH}"
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["zero_leakage"]["test_locked_in_step2"] is True
    assert cfg["zero_leakage"]["train_split"] == "train"
    assert cfg["zero_leakage"]["val_split"] == "val"
    assert cfg["seeds"] == [42, 123, 777]
    assert cfg["architectures"] == ["bilstm", "transformer"]
    assert cfg["model_hparams"]["vocab_size"] == 42
    assert cfg["model_hparams"]["num_segment_samples"] == 7
    assert cfg["model_hparams"]["wav2vec_dim"] == 768
    assert cfg["model_hparams"]["phone_gop_dim"] == 9
    assert cfg["model_hparams"]["boundary_gop_dim"] == 5
    print("[PASS] 1. Step 2 config JSON schema, paths, and test_locked_in_step2 == True verified.")
    return cfg


def verify_notebook_and_zero_leakage():
    assert NOTEBOOK_PATH.exists(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 7, f"Expected 7 code cells, got {len(code_cells)}"

    cell_sources = []
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src)
        assert "scenario_a_test_features" not in src, f"Zero-leakage violation in Cell {idx}: scenario_a_test_features"
        assert "test_annotations" not in src, f"Zero-leakage violation in Cell {idx}: test_annotations"
        cell_sources.append(src)

    print("[PASS] 2. Notebook JSON valid, 7/7 cells pass ast.parse(), ZERO test feature/annotation references.")
    return cell_sources


def verify_schema_alignment(cfg: dict, cell_sources: list):
    step1_nb = json.loads(STEP1_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    step1_cell5 = "".join([c for c in step1_nb["cells"] if c.get("cell_type") == "code"][4]["source"])
    step2_all = "\n".join(cell_sources)

    required_keys = [
        "phone_hidden",
        "phone_scalars",
        "boundary_hidden",
        "boundary_scalars",
        "canonical_ids",
        "eval_mask",
        "all_err_labels",
        "phonemic_err_labels",
        "boundary_has_addition",
        "l1",
    ]
    for k in required_keys:
        assert f'"{k}"' in step1_cell5, f"Key {k} missing from Step 1 Cell 5!"
        assert f'"{k}"' in step2_all, f"Key {k} missing from Step 2 notebook!"
    assert cfg["step1_schema"]["label_to_id"] == {"correct": 0, "substitution": 1, "deletion": 2}
    print("[PASS] 3. Schema alignment between Step 1 Cell 5 cache records and Step 2 notebook verified.")


def make_synthetic_records(lengths=(7, 12, 4), seed=42):
    rng = np.random.default_rng(seed)
    records = []
    l1s = ["Arabic", "Chinese", "Hindi"]
    for idx, L in enumerate(lengths):
        eval_mask = [True] * L
        if idx == 1 and L > 3:
            eval_mask[2] = False  # Simulate excluded_unresolved slot
        all_lbls = []
        phon_lbls = []
        for i in range(L):
            if not eval_mask[i]:
                all_lbls.append("unresolved")
                phon_lbls.append("unresolved")
            elif i % 5 == 1:
                all_lbls.append("substitution")
                phon_lbls.append("correct" if i == 1 else "substitution")
            elif i % 7 == 3:
                all_lbls.append("deletion")
                phon_lbls.append("deletion")
            else:
                all_lbls.append("correct")
                phon_lbls.append("correct")
        b_add = [1 if k in (0, L) else 0 for k in range(L + 1)]
        records.append({
            "utterance_key": f"read|SPK{idx}|p{idx}",
            "speaker_id": f"SPK{idx}",
            "l1": l1s[idx % len(l1s)],
            "prompt_id": f"p{idx}",
            "canonical_ids": rng.integers(3, 42, size=L).tolist(),
            "eval_mask": eval_mask,
            "all_err_labels": all_lbls,
            "phonemic_err_labels": phon_lbls,
            "boundary_has_addition": b_add,
            "phone_hidden": torch.randn(L, 7, 768, dtype=torch.float32),
            "phone_scalars": torch.randn(L, 9, dtype=torch.float32),
            "boundary_hidden": torch.randn(L + 1, 768, dtype=torch.float32),
            "boundary_scalars": torch.randn(L + 1, 5, dtype=torch.float32),
        })
    return records


def run_pytorch_unit_tests(cfg: dict, cell_sources: list):
    # Compile Cell 3 (Dataset, collate, Model) and Cell 4 (Losses, Evaluator) without modifying globals
    ns = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "np": np,
        "math": math,
        "Dataset": Dataset,
        "DataLoader": DataLoader,
        "roc_auc_score": _roc_auc_fallback,
        "average_precision_score": _ap_fallback,
        "CONFIG": cfg,
    }
    exec(compile(cell_sources[2], "<cell3>", "exec"), ns)
    exec(compile(cell_sources[3], "<cell4>", "exec"), ns)

    records = make_synthetic_records(lengths=(7, 12, 4), seed=123)
    p_scaler = {"mean": torch.zeros(9), "std": torch.ones(9)}
    b_scaler = {"mean": torch.zeros(5), "std": torch.ones(5)}
    ds = ns["TaskBCachedDataset"](records, p_scaler, b_scaler, cfg["step1_schema"]["label_to_id"])
    loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=ns["collate_task_b_batch"])
    batch = next(iter(loader))

    B, L_max = 3, 12
    assert batch["phone_eval_mask"].sum().item() == (7 + 11 + 4)  # 1 unresolved masked out

    loss_b1_fn = ns["MultiClassFocalLoss"](torch.tensor([0.5, 1.0, 1.5]), gamma=2.0)
    loss_b2_fn = ns["BinaryFocalLossWithLogits"](alpha=0.85, gamma=2.0)

    param_counts = {}
    for arch in cfg["architectures"]:
        torch.manual_seed(42)
        model = ns["TaskBDualHeadModel"](arch, cfg["model_hparams"])
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_counts[arch] = n_params

        # 1. Forward shapes + backward finite gradients
        model.train()
        logits_b1, logits_b2 = model(batch)
        assert logits_b1.shape == (B, L_max, 3), f"{arch} logits_b1 shape {logits_b1.shape}"
        assert logits_b2.shape == (B, L_max + 1), f"{arch} logits_b2 shape {logits_b2.shape}"

        lb1 = loss_b1_fn(logits_b1, batch["y_b1_all"], batch["phone_eval_mask"])
        lb2 = loss_b2_fn(logits_b2, batch["y_b2"], batch["boundary_valid_mask"])
        loss = lb1 + lb2
        loss.backward()
        assert torch.isfinite(loss).item()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"{arch} missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"{arch} non-finite grad on {name}"

        # 2. Padding & <EOS> placement invariance test (modify padding slots > L_i)
        model.eval()
        with torch.no_grad():
            ref_b1, ref_b2 = model(batch)
            pert_batch = {k: v.clone() if isinstance(v, torch.Tensor) else list(v) for k, v in batch.items()}
            for i, L in enumerate([7, 12, 4]):
                if L < L_max:
                    pert_batch["phone_hidden"][i, L:] = 999.0
                    pert_batch["phone_scalars"][i, L:] = -50.0
                    pert_batch["canonical_ids"][i, L:] = 41
                    pert_batch["boundary_hidden"][i, L + 1 :] = 888.0
                    pert_batch["boundary_scalars"][i, L + 1 :] = 25.0
            pert_b1, pert_b2 = model(pert_batch)
            for i, L in enumerate([7, 12, 4]):
                diff_b1 = float((ref_b1[i, :L] - pert_b1[i, :L]).abs().max().item())
                diff_b2 = float((ref_b2[i, : L + 1] - pert_b2[i, : L + 1]).abs().max().item())
                assert diff_b1 == 0.0, f"{arch} utt {i} phone padding leaked: {diff_b1}"
                assert diff_b2 == 0.0, f"{arch} utt {i} boundary/<EOS> padding leaked: {diff_b2}"

        # 3. Evaluator + checkpoint save/reload round-trip
        th = ns["calibrate_b2_threshold_on_train"](model, loader, torch.device("cpu"))
        ev = ns["evaluate_model"](model, loader, torch.device("cpu"), train_b2_threshold=th)
        cm = np.array(ev["head_b1"]["all_errors"]["multiclass"]["confusion_matrix"])
        assert cm.sum() == (7 + 11 + 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_p = Path(tmpdir) / f"{arch}_test.pt"
            torch.save({"model_state_dict": model.state_dict()}, ckpt_p)
            loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            model2 = ns["TaskBDualHeadModel"](arch, cfg["model_hparams"])
            model2.load_state_dict(loaded["model_state_dict"])
            model2.eval()
            with torch.no_grad():
                r2_b1, r2_b2 = model2(batch)
                assert torch.allclose(ref_b1, r2_b1) and torch.allclose(ref_b2, r2_b2)

    print(
        f"[PASS] 4. PyTorch forward/backward, <EOS> & padding invariance (0.0 diff), dual-view eval, "
        f"and checkpoint round-trip verified. Params: bilstm={param_counts['bilstm']:,}, "
        f"transformer={param_counts['transformer']:,}"
    )


def main():
    cfg = verify_config()
    cell_sources = verify_notebook_and_zero_leakage()
    verify_schema_alignment(cfg, cell_sources)
    run_pytorch_unit_tests(cfg, cell_sources)
    print("\nALL TASK B STEP 2 VERIFICATIONS PASSED (4/4).")


if __name__ == "__main__":
    main()
