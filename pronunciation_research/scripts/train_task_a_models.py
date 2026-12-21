#!/usr/bin/env python3
"""Train and evaluate Task A models (A1, A2, A3) on cached SpeechOcean762 features.

Strictly enforces zero test leakage: `official_test_125_features.pt` is NEVER loaded
unless `--evaluate-locked-test` is explicitly passed after model selection on `val_20`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from task_a_models import (  # noqa: E402
    TaskACachedDataset,
    build_task_a_model,
    collate_task_a_batch,
    compute_gop_scaler,
    compute_multitask_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = (
    REPO_ROOT / "pronunciation_research" / "datasets" / "speechocean762" / "processed" / "cached_features"
)
DEFAULT_OUT_DIR = REPO_ROOT / "pronunciation_research" / "reports" / "task_a_models"


def atomic_save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_torch(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    # Tie averaging
    sorted_a = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        if j - i > 1:
            avg = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg
        i = j
    return ranks


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    yt = y_true - y_true.mean()
    yp = y_pred - y_pred.mean()
    denom = float(np.sqrt((yt ** 2).sum() * (yp ** 2).sum()))
    return float((yt * yp).sum() / denom) if denom > 1e-12 else 0.0


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    return pearson_r(_rankdata(y_true), _rankdata(y_pred))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, scale: float = 1.0) -> dict[str, float]:
    yt = y_true * scale
    yp = y_pred * scale
    err = yp - yt
    return {
        "pcc": round(pearson_r(yt, yp), 4),
        "spearman": round(spearman_rho(yt, yp), 4),
        "mse": round(float(np.mean(err ** 2)), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
    }


@torch.no_grad()
def evaluate_split(model: nn.Module, loader: DataLoader, device: torch.device, phone_loss_mode: str) -> dict:
    model.eval()
    s_true, s_pred = [], []
    w_true, w_pred = [], []
    p_true, p_pred = [], []
    st_true, st_prob = [], []

    for batch in loader:
        bdev = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        out = model(bdev)
        s_true.append(batch["sent_norm"].numpy())
        s_pred.append(out["sent_out"].cpu().numpy())

        wm = batch["word_mask"]
        w_true.append(batch["word_acc_norm"][wm].numpy())
        w_pred.append(out["word_acc"].cpu()[wm].numpy())

        sm = batch["word_stress_mask"]
        if sm.any():
            st_true.append(batch["word_stress_lbl"][sm].numpy())
            st_prob.append(torch.sigmoid(out["word_stress_logits"].cpu()[sm]).numpy())

        pm = batch["phone_mask"]
        p_true.append(batch["phone_raw"][pm].numpy())
        if phone_loss_mode == "coral":
            p_ord = torch.sigmoid(out["phone_out"].cpu()[pm]).sum(dim=-1).numpy()
            p_pred.append(p_ord)
        else:
            p_pred.append((out["phone_out"].cpu()[pm] * 2.0).numpy())

    s_t = np.concatenate(s_true, axis=0)
    s_p = np.concatenate(s_pred, axis=0)
    w_t = np.concatenate(w_true, axis=0)
    w_p = np.concatenate(w_pred, axis=0)
    p_t = np.concatenate(p_true, axis=0)
    p_p = np.concatenate(p_pred, axis=0)

    sent_acc = regression_metrics(s_t[:, 0], s_p[:, 0], scale=10.0)
    sent_pros = regression_metrics(s_t[:, 1], s_p[:, 1], scale=10.0)
    sent_tot = regression_metrics(s_t[:, 2], s_p[:, 2], scale=10.0)
    word_acc = regression_metrics(w_t, w_p, scale=10.0)
    phone_acc = regression_metrics(p_t, p_p, scale=1.0)

    if st_true:
        st_t = np.concatenate(st_true, axis=0)
        st_p = np.concatenate(st_prob, axis=0)
        st_acc = float(np.mean((st_p >= 0.5) == (st_t >= 0.5)))
    else:
        st_acc = 0.0

    composite_pcc = (
        0.5 * ((sent_acc["pcc"] + sent_pros["pcc"] + sent_tot["pcc"]) / 3.0)
        + 0.25 * word_acc["pcc"]
        + 0.25 * phone_acc["pcc"]
    )
    return {
        "composite_pcc": round(float(composite_pcc), 4),
        "sentence_accuracy": sent_acc,
        "sentence_prosodic": sent_pros,
        "sentence_total": sent_tot,
        "word_accuracy": word_acc,
        "phone_accuracy": phone_acc,
        "word_stress_acc": round(st_acc, 4),
    }


def train_one_run(
    arch: str,
    seed: int,
    train_recs: list[dict],
    val_recs: list[dict],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, int]:
    set_seed(seed)
    scaler = compute_gop_scaler(train_recs)
    tr_ds = TaskACachedDataset(train_recs, scaler)
    va_ds = TaskACachedDataset(val_recs, scaler)

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, generator=g, collate_fn=collate_task_a_batch)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_task_a_batch)

    model = build_task_a_model(arch, phone_loss=args.phone_loss).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, args.epochs * len(tr_loader))
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (float(s + 1) / warmup_steps)
        if s < warmup_steps
        else 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps))),
    )

    best_pcc = -1e9
    best_epoch = -1
    patience_cnt = 0
    ckpt_path = args.output_dir / "checkpoints" / f"{arch}_seed{seed}_best.pt"
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch in tr_loader:
            bdev = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(bdev)
            loss, _ = compute_multitask_loss(out, bdev, phone_loss_mode=args.phone_loss)
            assert torch.isfinite(loss).item(), f"Non-finite loss in {arch} seed={seed} ep={epoch}"
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())

        val_res = evaluate_split(model, va_loader, device, args.phone_loss)
        if val_res["composite_pcc"] > best_pcc:
            best_pcc = val_res["composite_pcc"]
            best_epoch = epoch
            patience_cnt = 0
            atomic_save_torch({
                "arch": arch,
                "seed": seed,
                "epoch": epoch,
                "phone_loss": args.phone_loss,
                "n_params": n_params,
                "model_state_dict": model.state_dict(),
                "gop_scaler": scaler,
                "val_metrics": val_res,
            }, ckpt_path)
        else:
            patience_cnt += 1

        if epoch == 1 or epoch == args.epochs or patience_cnt == 0:
            print(
                f"[{arch.upper()} s={seed}] ep={epoch:02d} loss={ep_loss/max(len(tr_loader),1):.4f} "
                f"val_compPCC={val_res['composite_pcc']:.4f} sent_tot_PCC={val_res['sentence_total']['pcc']:.4f} "
                f"phone_PCC={val_res['phone_accuracy']['pcc']:.4f} ({time.perf_counter()-t0:.1f}s)"
            )
        if patience_cnt >= args.patience:
            break

    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_reload = build_task_a_model(arch, phone_loss=args.phone_loss).to(device)
    model_reload.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    final_val = evaluate_split(model_reload, va_loader, device, args.phone_loss)
    return {"seed": seed, "best_epoch": best_epoch, "n_params": n_params, "val": final_val}, n_params


def agg_mean_std(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=0)), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare Task A models (A1, A2, A3).")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-file", type=str, default="train_105_features.pt")
    parser.add_argument("--val-file", type=str, default="val_20_features.pt")
    parser.add_argument("--models", type=str, default="a1,a2,a3")
    parser.add_argument("--seeds", type=str, default="42,123,777")
    parser.add_argument("--phone-loss", type=str, default="huber", choices=["huber", "coral"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--evaluate-locked-test", action="store_true")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.evaluate_locked_test:
        comp = json.loads((args.output_dir / "task_a_val_comparison.json").read_text(encoding="utf-8"))
        winner = comp["winning_architecture"]
        test_recs = torch.load(args.cache_dir / "official_test_125_features.pt", map_location="cpu", weights_only=False)["records"]
        per_seed = []
        for s in seeds:
            ckpt = torch.load(args.output_dir / "checkpoints" / f"{winner}_seed{s}_best.pt", map_location="cpu", weights_only=False)
            m = build_task_a_model(winner, phone_loss=ckpt["phone_loss"]).to(device)
            m.load_state_dict(ckpt["model_state_dict"], strict=True)
            te_loader = DataLoader(TaskACachedDataset(test_recs, ckpt["gop_scaler"]), batch_size=args.batch_size, shuffle=False, collate_fn=collate_task_a_batch)
            per_seed.append({"seed": s, "test": evaluate_split(m, te_loader, device, ckpt["phone_loss"])})
        report = {"winning_architecture": winner, "per_seed": per_seed}
        atomic_save_json(report, args.output_dir / "task_a_locked_test_report.json")
        print(f"Saved locked test evaluation -> {args.output_dir / 'task_a_locked_test_report.json'}")
        return

    train_recs = torch.load(args.cache_dir / args.train_file, map_location="cpu", weights_only=False)["records"]
    val_recs = torch.load(args.cache_dir / args.val_file, map_location="cpu", weights_only=False)["records"]

    summary = {}
    per_seed_all = {}
    for arch in models:
        runs = []
        n_params = 0
        for s in seeds:
            r, n_params = train_one_run(arch, s, train_recs, val_recs, args, device)
            runs.append(r)
        per_seed_all[arch] = runs
        summary[arch] = {
            "n_params": n_params,
            "composite_pcc": agg_mean_std([r["val"]["composite_pcc"] for r in runs]),
            "sentence_accuracy_pcc": agg_mean_std([r["val"]["sentence_accuracy"]["pcc"] for r in runs]),
            "sentence_prosodic_pcc": agg_mean_std([r["val"]["sentence_prosodic"]["pcc"] for r in runs]),
            "sentence_total_pcc": agg_mean_std([r["val"]["sentence_total"]["pcc"] for r in runs]),
            "sentence_total_mae": agg_mean_std([r["val"]["sentence_total"]["mae"] for r in runs]),
            "word_accuracy_pcc": agg_mean_std([r["val"]["word_accuracy"]["pcc"] for r in runs]),
            "phone_accuracy_pcc": agg_mean_std([r["val"]["phone_accuracy"]["pcc"] for r in runs]),
        }

    winner = max(summary.keys(), key=lambda a: summary[a]["composite_pcc"]["mean"])
    report = {
        "phone_loss": args.phone_loss,
        "seeds": seeds,
        "summary_by_arch": summary,
        "winning_architecture": winner,
        "per_seed_runs": per_seed_all,
    }
    atomic_save_json(report, args.output_dir / "task_a_val_comparison.json")

    lines = [
        "| Model | Params | Composite PCC | Sent Total PCC | Sent Prosodic PCC | Word Acc PCC | Phone Acc PCC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arch in models:
        s = summary[arch]
        lines.append(
            f"| {arch.upper()} | {s['n_params']:,} | "
            f"{s['composite_pcc']['mean']:.4f}±{s['composite_pcc']['std']:.4f} | "
            f"{s['sentence_total_pcc']['mean']:.4f}±{s['sentence_total_pcc']['std']:.4f} | "
            f"{s['sentence_prosodic_pcc']['mean']:.4f}±{s['sentence_prosodic_pcc']['std']:.4f} | "
            f"{s['word_accuracy_pcc']['mean']:.4f}±{s['word_accuracy_pcc']['std']:.4f} | "
            f"{s['phone_accuracy_pcc']['mean']:.4f}±{s['phone_accuracy_pcc']['std']:.4f} |"
        )
    md_text = "\n".join(lines) + f"\n\nWinning architecture on val_20: **{winner.upper()}**\n"
    (args.output_dir / "task_a_val_comparison.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
