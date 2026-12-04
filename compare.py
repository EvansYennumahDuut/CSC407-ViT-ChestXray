"""Compare all trained models side by side.

Reads runs/<model>/test_metrics.json, history.json, test_probs.npy and test_labels.npy
for every model that has been trained and writes to runs/comparison/:
    model_comparison.csv / .md    headline metrics table
    per_disease_auc.csv           test ROC-AUC per disease and model
    metrics_comparison.png        grouped bar chart of the headline metrics
    per_disease_auc.png           per-disease ROC-AUC bars
    training_curves.png           train loss, val loss, val macro ROC-AUC per epoch
    screening_roc_cm.png          screening ROC curves + confusion matrices
    per_disease_roc.png           ROC curves for each of the 14 diseases

Usage:
    python compare.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve

from common import DISEASES
from models import DISPLAY, MODEL_NAMES

COLORS = {"vit_b16": "#d1495b", "densenet121": "#00798c", "mobilenetv2": "#edae49"}


def load_runs(runs_dir: Path) -> dict:
    runs = {}
    for name in MODEL_NAMES:
        d = runs_dir / name
        if not (d / "test_metrics.json").exists():
            continue
        runs[name] = {"metrics": json.loads((d / "test_metrics.json").read_text()),
                      "history": json.loads((d / "history.json").read_text())["history"]
                      if (d / "history.json").exists() else None,
                      "probs": np.load(d / "test_probs.npy")
                      if (d / "test_probs.npy").exists() else None,
                      "labels": np.load(d / "test_labels.npy")
                      if (d / "test_labels.npy").exists() else None}
    return runs


def summary_table(runs: dict) -> pd.DataFrame:
    rows = []
    for name, r in runs.items():
        m, s = r["metrics"], r["metrics"]["screening"]
        rows.append({"Model": DISPLAY[name], "Params (M)": m["params_M"],
                     "Train time (min)": m.get("train_minutes"),
                     "Inference (ms/img)": m["inference_ms_per_image"],
                     "Macro ROC-AUC": m["macro_roc_auc"],
                     "Macro Precision": m["macro_precision"],
                     "Macro Recall": m["macro_recall"], "Macro F1": m["macro_f1"],
                     "Label-wise Accuracy": m["label_wise_accuracy"],
                     "Screen ROC-AUC": s["roc_auc"], "Screen Accuracy": s["accuracy"],
                     "Screen Precision": s["precision"], "Screen Recall": s["recall"],
                     "Screen F1": s["f1"]})
    return pd.DataFrame(rows).set_index("Model")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    runs = load_runs(args.runs_dir)
    if not runs:
        raise SystemExit(f"No test_metrics.json under {args.runs_dir}/<model>/. Train first.")
    missing = [DISPLAY[m] for m in MODEL_NAMES if m not in runs]
    if missing:
        print(f"Note: no results yet for {', '.join(missing)}")
    out = args.runs_dir / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    # Tables
    summary = summary_table(runs)
    summary.to_csv(out / "model_comparison.csv")
    try:
        (out / "model_comparison.md").write_text(summary.round(4).to_markdown())
    except ImportError:  # tabulate not installed
        pass
    auc = pd.DataFrame({DISPLAY[n]: r["metrics"]["per_disease_roc_auc"]
                        for n, r in runs.items()}).reindex(DISEASES)
    auc.loc["MEAN"] = auc.mean()
    auc.to_csv(out / "per_disease_auc.csv")
    print(summary.round(4).to_string())
    print("\nPer disease, the winning model:\n"
          + auc.drop("MEAN").idxmax(axis=1).value_counts().to_string())

    colors = [COLORS[n] for n in runs]

    # Headline metrics
    cols = ["Macro ROC-AUC", "Macro Precision", "Macro Recall", "Macro F1",
            "Screen ROC-AUC", "Screen Precision", "Screen Recall", "Screen F1"]
    ax = summary[cols].T.plot.bar(figsize=(14, 5), color=colors, width=0.8)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on the test set")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out / "metrics_comparison.png", dpi=150)
    plt.close()

    # Per-disease AUC
    ax = auc.drop("MEAN").plot.bar(figsize=(16, 5), color=colors, width=0.8)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Per-disease ROC-AUC")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(out / "per_disease_auc.png", dpi=150)
    plt.close()

    # Training curves
    with_hist = {n: r for n, r in runs.items() if r["history"]}
    if with_hist:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        for n, r in with_hist.items():
            h = pd.DataFrame(r["history"])
            for ax, col in zip(axes, ["train_loss", "val_loss", "val_macro_auc"]):
                ax.plot(h.epoch, h[col], "-o", color=COLORS[n], label=DISPLAY[n])
        for ax, t in zip(axes, ["Training loss", "Validation loss", "Validation macro ROC-AUC"]):
            ax.set(title=t, xlabel="epoch")
            ax.grid(alpha=0.3)
            ax.legend()
        plt.tight_layout()
        plt.savefig(out / "training_curves.png", dpi=150)
        plt.close()

    # Screening ROC + confusion matrices, and per-disease ROC (need saved probabilities)
    with_probs = {n: r for n, r in runs.items() if r["probs"] is not None
                  and r["labels"] is not None}
    if with_probs:
        fig, axes = plt.subplots(1, len(with_probs) + 1, figsize=(5 * (len(with_probs) + 1), 4.5))
        for n, r in with_probs.items():
            y_any, s_any = r["labels"].max(1), r["probs"].max(1)
            fpr, tpr, _ = roc_curve(y_any, s_any)
            axes[0].plot(fpr, tpr, color=COLORS[n],
                         label=f"{DISPLAY[n]} (AUC {roc_auc_score(y_any, s_any):.3f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=1)
        axes[0].set(title="Screening ROC: any disease vs No Finding",
                    xlabel="False positive rate", ylabel="True positive rate")
        axes[0].legend()
        for ax, (n, r) in zip(axes[1:], with_probs.items()):
            cm = np.array(r["metrics"]["screening"]["confusion_matrix"])
            ConfusionMatrixDisplay(cm, display_labels=["No Finding", "Disease"]).plot(
                ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"{DISPLAY[n]} - screening")
        plt.tight_layout()
        plt.savefig(out / "screening_roc_cm.png", dpi=150)
        plt.close()

        best = summary["Macro ROC-AUC"].idxmax()
        fig, axes = plt.subplots(2, 7, figsize=(24, 7))
        for k, ax in enumerate(axes.flat):
            for n, r in with_probs.items():
                y = r["labels"][:, k]
                if 0 < y.sum() < len(y):
                    fpr, tpr, _ = roc_curve(y, r["probs"][:, k])
                    ax.plot(fpr, tpr, color=COLORS[n], lw=1.5 if DISPLAY[n] == best else 1)
            ax.plot([0, 1], [0, 1], "k--", lw=0.7)
            ax.set_title(DISEASES[k], fontsize=10)
        fig.legend([DISPLAY[n] for n in with_probs], loc="upper center", ncol=3)
        fig.suptitle("Per-disease ROC curves (test)", y=1.02)
        plt.tight_layout()
        plt.savefig(out / "per_disease_roc.png", dpi=150, bbox_inches="tight")
        plt.close()

    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
