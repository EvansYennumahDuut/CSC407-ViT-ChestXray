"""Exploratory look at the data: label prevalence per split and two overview figures.

Writes to runs/eda/:
    prevalence.csv              % of images with each label, per split
    label_distribution.png      images per disease, and diseases per image
    samples.png                 8 random X-rays with their labels

Usage:
    python eda.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from common import DISEASES
from data import describe_split, find_data_dir, load_metadata, make_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=None, help="default: search /kaggle/input")
    p.add_argument("--train-samples", type=int, default=40000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("runs/eda"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    root = find_data_dir(args.data_dir)
    df = load_metadata(root)
    split = make_split(df, root, args.train_samples or None, args.val_samples or None,
                       None, args.seed)
    print(f"{len(df):,} images on disk | "
          + " | ".join(f"{k} {len(v):,}" for k, v in split.items()))
    prev = describe_split(split)
    prev.to_csv(args.out_dir / "prevalence.csv")
    print(f"\nLabel prevalence (%):\n{prev}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    df[DISEASES].sum().sort_values().plot.barh(ax=axes[0], color="#3b6ea5")
    axes[0].set_title("Number of images per disease (full dataset)")
    df[DISEASES].sum(axis=1).value_counts().sort_index().plot.bar(ax=axes[1], color="#3b6ea5")
    axes[1].set_title("Diseases per image (0 = No Finding)")
    axes[1].set_xlabel("# labels")
    plt.tight_layout()
    plt.savefig(args.out_dir / "label_distribution.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (_, r) in zip(axes.flat, df.sample(8, random_state=1).iterrows()):
        ax.imshow(Image.open(r["path"]).convert("L"), cmap="gray")
        ax.axis("off")
        ax.set_title(r["Finding Labels"].replace("|", "\n"), fontsize=9)
    plt.tight_layout()
    plt.savefig(args.out_dir / "samples.png", dpi=150)
    plt.close()
    print(f"\nWritten to {args.out_dir}/")


if __name__ == "__main__":
    main()
