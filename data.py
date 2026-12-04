"""NIH ChestX-ray14: find the data, build the patient-wise split, cache images, make loaders.

Split (same as the Kaggle notebook):
  * test       = the official test_list.txt (25,596 images), never touched before testing
  * train/val  = the official train_val_list.txt, split 90/10 by *patient* so that no
                 patient appears in both, then randomly sub-sampled (default 40,000 / 5,000)

Decoding 1024x1024 PNGs every epoch makes the CPU the bottleneck, so every image is
resized once to IMG_SIZE x IMG_SIZE grayscale and stored in a .npy cache.
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from common import DISEASES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- metadata and split
def find_data_dir(data_dir: str | None = None) -> str:
    """Folder holding Data_Entry_2017*.csv (default: search /kaggle/input)."""
    root = data_dir or "/kaggle/input"
    hits = glob.glob(os.path.join(root, "**", "Data_Entry_2017*.csv"), recursive=True)
    if not hits:
        raise FileNotFoundError(
            f"Data_Entry_2017*.csv not found under {root}. On Kaggle, add the "
            "'nih-chest-xrays/data' dataset; elsewhere pass --data-dir.")
    return os.path.dirname(hits[0])


def load_metadata(data_dir: str) -> pd.DataFrame:
    """One row per image found on disk, with a 0/1 column per disease and its file path."""
    csv = glob.glob(os.path.join(data_dir, "Data_Entry_2017*.csv"))[0]
    paths = glob.glob(os.path.join(data_dir, "images_*", "images", "*.png"))
    if not paths:  # flat or differently nested copies of the dataset
        paths = glob.glob(os.path.join(data_dir, "**", "*.png"), recursive=True)
    path_of = {os.path.basename(p): p for p in paths}

    df = pd.read_csv(csv)
    df = df[df["Image Index"].isin(path_of)].reset_index(drop=True)
    df["path"] = df["Image Index"].map(path_of)
    for d in DISEASES:
        df[d] = df["Finding Labels"].str.contains(d, regex=False).astype(np.uint8)
    df["any_disease"] = (df[DISEASES].sum(axis=1) > 0).astype(np.uint8)
    return df


def _read_list(data_dir: str, name: str) -> set:
    f = glob.glob(os.path.join(data_dir, "**", name), recursive=True)[0]
    with open(f) as fh:
        return set(fh.read().split())


def _subsample(d: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    d = d if (n is None or n >= len(d)) else d.sample(n=n, random_state=seed)
    return d.reset_index(drop=True)


def make_split(df: pd.DataFrame, data_dir: str, train_samples: int | None = 40000,
               val_samples: int | None = 5000, test_samples: int | None = None,
               seed: int = 42) -> dict[str, pd.DataFrame]:
    trainval_ids = _read_list(data_dir, "train_val_list.txt")
    test_ids = _read_list(data_dir, "test_list.txt")
    trainval = df[df["Image Index"].isin(trainval_ids)]
    test = df[df["Image Index"].isin(test_ids)]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    tr_idx, va_idx = next(gss.split(trainval, groups=trainval["Patient ID"]))
    split = {"train": _subsample(trainval.iloc[tr_idx], train_samples, seed),
             "val": _subsample(trainval.iloc[va_idx], val_samples, seed),
             "test": _subsample(test, test_samples, seed)}

    for a, b in [("train", "test"), ("train", "val"), ("val", "test")]:
        shared = set(split[a]["Patient ID"]) & set(split[b]["Patient ID"])
        assert not shared, f"patient leakage between {a} and {b}: {len(shared)} patients"
    return split


def describe_split(split: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Label prevalence (%) per split."""
    return pd.DataFrame({name: d[DISEASES + ["any_disease"]].mean() * 100
                         for name, d in split.items()}).round(2)


# ---------------------------------------------------------------- image cache
class _PngReader(Dataset):
    def __init__(self, paths, img_size):
        self.paths, self.img_size = list(paths), img_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("L").resize(
            (self.img_size, self.img_size), Image.BILINEAR)
        return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy())


def build_cache(d: pd.DataFrame, name: str, img_size: int, cache_dir: Path,
                workers: int = 4) -> np.ndarray:
    """Resize every image once and keep the uint8 array on disk; reuse it if present."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"cache_{name}_{img_size}_{len(d)}.npy"
    if f.exists():
        return np.load(f)
    arr = np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8,
                                    shape=(len(d), img_size, img_size))
    loader = DataLoader(_PngReader(d["path"], img_size), batch_size=128, num_workers=workers)
    i = 0
    for batch in tqdm(loader, desc=f"caching {name}"):
        arr[i:i + len(batch)] = batch.numpy()
        i += len(batch)
    arr.flush()
    del arr
    return np.load(f)


# ---------------------------------------------------------------- datasets and loaders
# No horizontal flip: the heart sits on the left, so a mirrored X-ray is anatomically wrong.
TRAIN_TF = T.Compose([
    T.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    T.ColorJitter(brightness=0.1, contrast=0.1),
])


class XrayDataset(Dataset):
    """Cached grayscale images -> normalised 3-channel tensors + 14 float labels."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, augment: bool = False):
        self.X, self.Y, self.augment = X, Y, augment
        self.norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).float().div(255).unsqueeze(0).repeat(3, 1, 1)
        if self.augment:
            x = TRAIN_TF(x)
        return self.norm(x), torch.from_numpy(self.Y[i])


def labels_of(d: pd.DataFrame) -> np.ndarray:
    return d[DISEASES].values.astype(np.float32)


def make_loaders(split: dict[str, pd.DataFrame], img_size: int, batch_size: int,
                 cache_dir: Path, workers: int = 4) -> dict[str, DataLoader]:
    loaders = {}
    for name, d in split.items():
        X = build_cache(d, name, img_size, cache_dir, workers)
        train = name == "train"
        loaders[name] = DataLoader(XrayDataset(X, labels_of(d), augment=train),
                                   batch_size=batch_size, shuffle=train, drop_last=train,
                                   num_workers=workers, pin_memory=torch.cuda.is_available())
    return loaders


def load_data(data_dir: str | None, img_size: int, batch_size: int, cache_dir: Path,
              train_samples: int | None, val_samples: int | None, test_samples: int | None,
              seed: int, workers: int):
    """Everything train.py / evaluate.py need: (split dataframes, loaders)."""
    root = find_data_dir(data_dir)
    df = load_metadata(root)
    split = make_split(df, root, train_samples, val_samples, test_samples, seed)
    return split, make_loaders(split, img_size, batch_size, cache_dir, workers)
