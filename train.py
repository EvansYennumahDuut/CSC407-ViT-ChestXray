"""Train one model for 14-disease chest X-ray classification, then test it.

Usage examples:
    python train.py --model vit_b16
    python train.py --model densenet121
    python train.py --model mobilenetv2
    # quick CPU smoke test on a few hundred images:
    python train.py --model mobilenetv2 --train-samples 256 --val-samples 64 \
        --test-samples 64 --epochs 1 --img-size 128 --batch-size 16 --workers 0

Defaults reproduce the Kaggle run: 224x224 input, 40,000 train / 5,000 val images,
full official test set, 5 epochs, batch 64, AdamW + one-cycle (cosine) schedule,
mixed precision on GPU, best epoch chosen by validation macro ROC-AUC.

Outputs go to runs/<model>/: best.pt, history.json, training_curves.png,
plus the test-set results written by evaluate.py.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from common import count_parameters, get_device, set_seed, unwrap
from data import describe_split, load_data
from evaluate import evaluate_on_test, macro_auc, predict
from models import DISPLAY, MODEL_NAMES, build_model, default_lr


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None,
                   help="default: 3e-5 for vit_b16, 1e-4 for the CNNs")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--train-samples", type=int, default=40000,
                   help="training images to sample (0 = all, about 77k)")
    p.add_argument("--val-samples", type=int, default=5000, help="0 = all")
    p.add_argument("--test-samples", type=int, default=0,
                   help="0 = the full official test set (25,596 images)")
    p.add_argument("--no-pretrained", action="store_true",
                   help="start from random weights instead of ImageNet")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    p.add_argument("--data-dir", default=None, help="default: search /kaggle/input")
    p.add_argument("--cache-dir", type=Path, default=Path("cache"),
                   help="where the resized image arrays are kept between runs")
    p.add_argument("--workers", type=int, default=4,
                   help="data-loading processes; use 0 if you run out of memory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("runs"))
    args = p.parse_args()
    args.lr = args.lr or default_lr(args.model)
    for k in ("train_samples", "val_samples", "test_samples"):
        setattr(args, k, getattr(args, k) or None)  # 0 -> None = use everything
    return args


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, desc):
    model.train()
    total, seen = 0.0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=scaler.is_enabled()):
            loss = criterion(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * len(x)
        seen += len(x)
    return total / seen


def plot_history(history, title, path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "o-", label="val")
    axes[0].set_title("BCE loss")
    axes[1].plot(epochs, [h["val_macro_auc"] for h in history], "o-", label="val macro ROC-AUC")
    axes[1].set_title("Validation macro ROC-AUC")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = args.out_dir / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    split, loaders = load_data(args.data_dir, args.img_size, args.batch_size, args.cache_dir,
                               args.train_samples, args.val_samples, args.test_samples,
                               args.seed, args.workers)
    print(f"Device: {device} | GPUs: {torch.cuda.device_count()}")
    print("Images: " + " | ".join(f"{k} {len(v):,}" for k, v in split.items()))
    print(f"Label prevalence (%):\n{describe_split(split)}\n")

    model = build_model(args.model, pretrained=not args.no_pretrained,
                        img_size=args.img_size).to(device)
    print(f"{DISPLAY[args.model]}: {count_parameters(model) / 1e6:.1f} M parameters, "
          f"input {args.img_size}x{args.img_size}, lr {args.lr}")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(loaders["train"]),
        pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    history, best_auc, best_epoch = [], -1.0, 0
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, scheduler,
                                  scaler, device, f"{args.model} epoch {epoch}/{args.epochs}")
        y_val, p_val, val_loss = predict(model, loaders["val"], device, criterion)
        val_auc = macro_auc(y_val, p_val)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
                        "val_macro_auc": val_auc})
        print(f"epoch {epoch}: train_loss {tr_loss:.4f} | val_loss {val_loss:.4f} | "
              f"val macro-AUC {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            torch.save({"model_state": unwrap(model).state_dict(), "config": config,
                        "epoch": epoch, "val_macro_auc": val_auc}, out_dir / "best.pt")

    train_min = (time.perf_counter() - start) / 60
    (out_dir / "history.json").write_text(json.dumps(
        {"config": config, "history": history, "best_epoch": best_epoch,
         "train_minutes": train_min}, indent=2))
    plot_history(history, f"{DISPLAY[args.model]} training", out_dir / "training_curves.png")

    # Test the best checkpoint, not the last epoch.
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    unwrap(model).load_state_dict(ckpt["model_state"])
    evaluate_on_test(model, loaders, device, out_dir, args.model, args.img_size,
                     extra={"best_epoch": best_epoch, "epochs_run": len(history),
                            "train_minutes": round(train_min, 1),
                            "best_val_macro_auc": best_auc, "img_size": args.img_size,
                            "train_samples": len(split["train"]),
                            "pretrained": not args.no_pretrained})


if __name__ == "__main__":
    main()
