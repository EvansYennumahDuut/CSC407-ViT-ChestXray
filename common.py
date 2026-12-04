"""Small shared helpers: labels, reproducibility, device selection, parameter counts."""
import os
import random

import numpy as np
import torch

# The 14 ChestX-ray14 disease labels, in the order used for every output column.
DISEASES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
            "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
            "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying model when it is wrapped in nn.DataParallel."""
    return model.module if hasattr(model, "module") else model
