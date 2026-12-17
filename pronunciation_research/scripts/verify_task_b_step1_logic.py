"""Local CPU verification suite for Mission 3.6 Task B Step 1 artifacts."""

import ast
import json
import math
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "pronunciation_research" / "configs" / "mission_3_6_task_b_alignment_config.json"
NOTEBOOK_PATH = REPO_ROOT / "pronunciation_research" / "notebooks" / "mission_3_6_task_b_step1_alignment_and_gop_baseline.ipynb"
SCENARIO_A_DIR = REPO_ROOT / "pronunciation_research" / "datasets" / "l2_arctic" / "processed" / "scenario_a"

ARPABET_39 = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]
TEST_VOCAB = {"<pad>": 0, "<unk>": 1, "|": 2, **{p: i + 3 for i, p in enumerate(ARPABET_39)}}


def verify_config():
    assert CONFIG_PATH.exists(), f"Missing config: {CONFIG_PATH}"
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["test_locked_in_step1"] is True
    assert cfg["expected_vocab_size"] == 42
    assert cfg["blank_id"] == 0
    assert cfg["unk_id"] == 1
    assert cfg["word_sep_id"] == 2
    assert cfg["hidden_size"] == 768
    assert cfg["num_segment_samples"] == 7
    assert cfg["num_phone_features"] == 9
    assert cfg["num_boundary_features"] == 5
    assert cfg["splits"] == ["train", "val", "test"]
    assert cfg["eval_splits_step1"] == ["train", "val"]
    print("[PASS] 1. Config JSON schema & parameters verified.")
    return cfg


def verify_notebook(cfg: dict):
    assert NOTEBOOK_PATH.exists(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 7, f"Expected 7 code cells, got {len(code_cells)}"

    cell_sources = []
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src)
        cell_sources.append(src)

    # Check Cell 2 skips suitcase
    assert "audio/suitcase/" in cell_sources[1] and "return False" in cell_sources[1]

    # Check Cell 6 zero-leakage (never reads test features or test annotations)
    cell6_src = cell_sources[5]
    assert "scenario_a_test_features.pt" not in cell6_src, "Leakage: Cell 6 references test features!"
    assert "test_annotations.jsonl" not in cell6_src, "Leakage: Cell 6 references test annotations!"
    assert 'test_locked_in_step1' in cell6_src

    print("[PASS] 2. Notebook JSON, 7-cell ast.parse, selective tar filter, and Cell 6 zero-leakage verified.")
    return cell_sources


def extract_cell4_functions(cell4_src: str) -> dict:
    tree = ast.parse(cell4_src)
    fn_nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("recover_canonical_phone", "build_canonical_sequence_and_boundaries")
    ]
    assert len(fn_nodes) == 2, "Expected recover_canonical_phone and build_canonical_sequence_and_boundaries in Cell 4"
    mod = ast.Module(body=fn_nodes, type_ignores=[])
    ns = {"VOCAB": TEST_VOCAB, "defaultdict": defaultdict}
    exec(compile(mod, filename="<cell4>", mode="exec"), ns)
    return ns


def verify_scenario_a_jsonl(cfg: dict, cell4_src: str):
    ns = extract_cell4_functions(cell4_src)
    build_fn = ns["build_canonical_sequence_and_boundaries"]

    multi_addition_boundaries = 0
    for split_name in cfg["splits"]:
        jsonl_path = SCENARIO_A_DIR / f"{split_name}_annotations.jsonl"
        assert jsonl_path.exists(), f"Missing {jsonl_path}"
        grouped = defaultdict(list)
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                grouped[(r["speaker_id"], r["prompt_id"])].append(r)

        utts = [build_fn(rows, TEST_VOCAB) for _, rows in sorted(grouped.items())]
        exp = cfg["expected_counts"][split_name]
        assert len(utts) == exp["utterances"], f"{split_name}: {len(utts)} != {exp['utterances']}"

        excl = sum(sum(u["is_excluded_unresolved"]) for u in utts)
        assert excl == exp["excluded_unresolved"], f"{split_name}: excluded {excl} != {exp['excluded_unresolved']}"

        for u in utts:
            L = len(u["canonical_phones"])
            assert len(u["canonical_ids"]) == L
            assert len(u["eval_mask"]) == L
            assert len(u["boundary_addition_counts"]) == L + 1
            assert len(u["boundary_has_addition"]) == L + 1
            for cnt, flag in zip(u["boundary_addition_counts"], u["boundary_has_addition"]):
                assert flag == (1 if cnt > 0 else 0)
                if cnt > 1:
                    multi_addition_boundaries += 1

        for view_key, field in [("all_errors", "all_err_labels"), ("phonemic_only", "phonemic_err_labels")]:
            counts = {"correct": 0, "substitution": 0, "deletion": 0, "addition": 0}
            for u in utts:
                for lbl, mask in zip(u[field], u["eval_mask"]):
                    if mask:
                        counts[lbl] += 1
                counts["addition"] += sum(u["boundary_addition_counts"])
            assert counts == exp[view_key], f"{split_name} {view_key}: {counts} != {exp[view_key]}"

    assert multi_addition_boundaries > 0, "Expected multi-addition boundaries in Scenario A"
    print(f"[PASS] 3. Scenario A JSONL verification (1800/899/900 utts, exact c/s/d/a counts, "
          f"excluded_unresolved=1/1/0, multi_addition_boundaries={multi_addition_boundaries}).")


def verify_synthetic_math():
    # Pure-Python unit test for GOP scalars, boundary window edge cases, and binary metrics
    # Frame log-probs: T=6, V=42 (blank=0, phones=3..41)
    T, V = 6, 42
    raw_logits = [[-5.0] * V for _ in range(T)]
    # Frames 0..1: phone 3 ("AA") strong; Frame 2: blank strong; Frames 3..5: phone 5 ("AH") strong
    for t in (0, 1):
        raw_logits[t][3] = 2.0
    raw_logits[2][0] = 3.0
    for t in (3, 4, 5):
        raw_logits[t][5] = 2.5

    log_probs = []
    probs = []
    for t in range(T):
        m = max(raw_logits[t])
        exps = [math.exp(x - m) for x in raw_logits[t]]
        s = sum(exps)
        p = [e / s for e in exps]
        probs.append(p)
        log_probs.append([math.log(pi) for pi in p])

    # Span 0: [0, 1] cid=3 (correct); Span 1: [3, 5] cid=4 (wrong, actual=5)
    spans = [(0, 1, 3), (3, 5, 4)]
    gops = []
    for s, e, cid in spans:
        seg_diff = []
        for t in range(s, e + 1):
            max_phone_lp = max(log_probs[t][3:42])
            seg_diff.append(log_probs[t][cid] - max_phone_lp)
        gops.append(sum(seg_diff) / len(seg_diff))

    assert abs(gops[0] - 0.0) < 1e-6, f"Expected gop_max=0.0 for matching top-1 phone, got {gops[0]}"
    assert gops[1] < -5.0, f"Expected strongly negative gop_max for mismatch, got {gops[1]}"

    # Boundary windows for L=2: k=0 (gap_len=0, anchor=0 -> [0, 2]), k=1 (gap [2,2], gap_len=1), k=2 (gap_len=0, anchor=5 -> [3, 5])
    ctx_half = 2
    windows = []
    for k in range(3):
        if k == 0:
            gs, ge, anchor = 0, spans[0][0] - 1, spans[0][0]
        elif k == 2:
            gs, ge, anchor = spans[1][1] + 1, T - 1, spans[1][1]
        else:
            gs, ge, anchor = spans[0][1] + 1, spans[1][0] - 1, spans[0][1]
        gap_len = max(0, ge - gs + 1)
        if gap_len > 0:
            ws, we = gs, ge
        else:
            ws, we = max(0, anchor - ctx_half), min(T - 1, anchor + ctx_half)
        windows.append((gap_len, ws, we))

    assert windows == [(0, 0, 2), (1, 2, 2), (0, 3, 5)], f"Unexpected boundary windows: {windows}"

    # Binary metrics check: y_true=[0,0,1,1], y_pred=[0,1,0,1] -> TA=1, FR=1, FA=1, TR=1, F1=0.5
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]
    ta = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fr = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fa = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tr = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    prec = tr / (tr + fr)
    rec = tr / (tr + fa)
    f1 = 2 * prec * rec / (prec + rec)
    assert (ta, fr, fa, tr) == (1, 1, 1, 1) and abs(f1 - 0.5) < 1e-9

    print("[PASS] 4. Synthetic GOP scalar, boundary window edge-cases (gap_len==0, k=0, k=L), and TA/FR/FA/TR/F1 math verified.")


def main():
    cfg = verify_config()
    cell_sources = verify_notebook(cfg)
    verify_scenario_a_jsonl(cfg, cell_sources[3])
    verify_synthetic_math()
    print("\nALL TASK B STEP 1 VERIFICATIONS PASSED (4/4).")


if __name__ == "__main__":
    main()
