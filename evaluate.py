"""Evaluate a trained model on the test set.

Metrics (Group 17 brief): accuracy, precision, recall, F1-score and ROC-AUC, for
  * the multi-label task (14 diseases): per-disease and macro ROC-AUC, macro precision /
    recall / F1 and label-wise accuracy;
  * the screening task (any disease vs. "No Finding"): an image's score is its highest
    disease probability.

Diseases are rare, so a fixed 0.5 threshold would almost never predict "positive". For each
disease (and for screening) the threshold that maximises F1 on the VALIDATION set is chosen,
then applied unchanged to the test set.

Usage:
    python evaluate.py --checkpoint runs/vit_b16/best.pt
    # a raw state_dict (e.g. best_ViT-B_16.pt from the Kaggle run) needs --model:
    python evaluate.py --checkpoint best_ViT-B_16.pt --model vit_b16
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

from common import DISEASES, count_parameters, get_device, unwrap
from data import load_data
from models import DISPLAY, MODEL_NAMES, build_model


# ---------------------------------------------------------------- prediction
@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Return (y_true, probabilities, mean_loss_or_None), both arrays shaped (N, 14)."""
    model.eval()
    ys, probs, total_loss = [], [], 0.0
    for x, y in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True)).float()
        if criterion is not None:
            total_loss += criterion(logits, y.to(device)).item() * len(y)
        probs.append(torch.sigmoid(logits).cpu())
        ys.append(y)
    y_true = torch.cat(ys).numpy()
    loss = total_loss / max(1, len(y_true)) if criterion is not None else None
    return y_true, torch.cat(probs).numpy(), loss


@torch.no_grad()
def time_inference(model, img_size: int, device, warmup: int = 10, runs: int = 50) -> float:
    """Milliseconds for one image on one device (batch of 1)."""
    model = unwrap(model).eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000


# ---------------------------------------------------------------- metrics
def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mean ROC-AUC over diseases that have both classes present."""
    aucs = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])
            if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(aucs))


def best_threshold(y, p) -> float:
    grid = np.linspace(0.01, 0.9, 90)
    y = np.asarray(y).astype(int)
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def tune_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> tuple[np.ndarray, float]:
    """Per-disease thresholds and the screening threshold, all tuned on validation data."""
    per_disease = np.array([best_threshold(y_val[:, k], p_val[:, k])
                            for k in range(len(DISEASES))])
    screening = best_threshold(y_val.max(1), p_val.max(1))
    return per_disease, screening


def compute_metrics(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray,
                    screen_threshold: float) -> dict:
    y = y.astype(int)
    pred = (p >= thresholds).astype(int)
    y_any, s_any = y.max(1), p.max(1)
    pred_any = (s_any >= screen_threshold).astype(int)
    per_auc = {d: float(roc_auc_score(y[:, k], p[:, k])) for k, d in enumerate(DISEASES)
               if 0 < y[:, k].sum() < len(y)}
    return {
        "macro_roc_auc": float(np.mean(list(per_auc.values()))),
        "macro_precision": float(precision_score(y, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "label_wise_accuracy": float((pred == y).mean()),
        "per_disease_roc_auc": per_auc,
        "thresholds": dict(zip(DISEASES, map(float, thresholds))),
        "screening": {
            "roc_auc": float(roc_auc_score(y_any, s_any)),
            "accuracy": float(accuracy_score(y_any, pred_any)),
            "precision": float(precision_score(y_any, pred_any, zero_division=0)),
            "recall": float(recall_score(y_any, pred_any, zero_division=0)),
            "f1": float(f1_score(y_any, pred_any, zero_division=0)),
            "threshold": float(screen_threshold),
            "confusion_matrix": confusion_matrix(y_any, pred_any, labels=[0, 1]).tolist(),
        },
    }


# ---------------------------------------------------------------- plots
def plot_screening(y_any, s_any, cm, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fpr, tpr, _ = roc_curve(y_any, s_any)
    axes[0].plot(fpr, tpr, label=f"AUC {roc_auc_score(y_any, s_any):.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(title="Screening ROC: any disease vs No Finding",
                xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend()
    ConfusionMatrixDisplay(np.array(cm), display_labels=["No Finding", "Disease"]).plot(
        ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title("Screening confusion matrix (test)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_disease_roc(y, p, title, path):
    fig, axes = plt.subplots(2, 7, figsize=(24, 7))
    for k, ax in enumerate(axes.flat):
        if 0 < y[:, k].sum() < len(y):
            fpr, tpr, _ = roc_curve(y[:, k], p[:, k])
            ax.plot(fpr, tpr, label=f"{roc_auc_score(y[:, k], p[:, k]):.3f}")
            ax.legend(loc="lower right", fontsize=8)
        ax.plot([0, 1], [0, 1], "k--", lw=0.7)
        ax.set_title(DISEASES[k], fontsize=10)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- the full test step
def evaluate_on_test(model, loaders, device, out_dir: Path, name: str, img_size: int,
                     extra: dict | None = None) -> dict:
    """Tune thresholds on val, test once, write every artefact to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_val, p_val, _ = predict(model, loaders["val"], device)
    y_test, p_test, _ = predict(model, loaders["test"], device)
    thresholds, screen_th = tune_thresholds(y_val, p_val)
    m = compute_metrics(y_test, p_test, thresholds, screen_th)

    m.update({"model": name, "display_name": DISPLAY[name],
              "params_M": round(count_parameters(model) / 1e6, 1),
              "inference_ms_per_image": round(time_inference(model, img_size, device), 2),
              "n_test": int(len(y_test)), **(extra or {})})

    (out_dir / "test_metrics.json").write_text(json.dumps(m, indent=2))
    np.save(out_dir / "test_probs.npy", p_test)
    np.save(out_dir / "test_labels.npy", y_test.astype(np.uint8))
    pd.Series(m["per_disease_roc_auc"], name=DISPLAY[name]).to_csv(
        out_dir / "per_disease_auc.csv", header=True)
    plot_screening(y_test.max(1), p_test.max(1), m["screening"]["confusion_matrix"],
                   f"{DISPLAY[name]}: screening", out_dir / "screening_roc_cm.png")
    plot_per_disease_roc(y_test, p_test, f"{DISPLAY[name]}: per-disease ROC (test)",
                         out_dir / "per_disease_roc.png")

    s = m["screening"]
    print(f"\n{DISPLAY[name]} on {len(y_test):,} test images\n"
          f"  macro ROC-AUC {m['macro_roc_auc']:.4f} | macro F1 {m['macro_f1']:.4f} | "
          f"label-wise acc {m['label_wise_accuracy']:.4f}\n"
          f"  screening: AUC {s['roc_auc']:.4f} | recall {s['recall']:.4f} | "
          f"precision {s['precision']:.4f} | F1 {s['f1']:.4f}\n"
          f"  {m['params_M']} M params, {m['inference_ms_per_image']} ms/image\n"
          f"  written to {out_dir}/")
    return m


def load_checkpoint(path: Path, model_name: str | None, device):
    """Accept train.py checkpoints (dict with config) or a raw state_dict (needs --model)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if "model_state" in ckpt:
        return ckpt["model_state"], ckpt["config"]
    if model_name is None:
        raise SystemExit("This checkpoint is a raw state_dict: pass --model "
                         f"({', '.join(MODEL_NAMES)}).")
    return ckpt, {"model": model_name}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model", choices=MODEL_NAMES, default=None)
    p.add_argument("--data-dir", default=None, help="default: search /kaggle/input")
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--out-dir", type=Path, default=None, help="default: next to the checkpoint")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = get_device()
    state, cfg = load_checkpoint(args.checkpoint, args.model, device)
    name = cfg["model"]
    img_size = cfg.get("img_size", 224)
    _, loaders = load_data(args.data_dir or cfg.get("data_dir"), img_size, args.batch_size,
                           args.cache_dir, cfg.get("train_samples", 40000),
                           cfg.get("val_samples", 5000), cfg.get("test_samples"),
                           cfg.get("seed", 42), args.workers)
    model = build_model(name, pretrained=False, img_size=img_size)
    model.load_state_dict(state)
    model.to(device)
    evaluate_on_test(model, loaders, device, args.out_dir or args.checkpoint.parent, name,
                     img_size)


if __name__ == "__main__":
    main()
