"""The three models compared: ViT-B/16, DenseNet-121 and MobileNetV2.

All start from ImageNet-pretrained weights from `timm` and get a new 14-output head
(one independent yes/no output per disease, trained with BCEWithLogitsLoss).
"""
import timm
import torch.nn as nn

from common import DISEASES

# name -> (display name, timm checkpoint, default learning rate)
MODELS = {
    "vit_b16": ("ViT-B/16", "vit_base_patch16_224.augreg_in21k_ft_in1k", 3e-5),
    "densenet121": ("DenseNet-121", "densenet121.tv_in1k", 1e-4),
    "mobilenetv2": ("MobileNetV2", "mobilenetv2_100.ra_in1k", 1e-4),
}
MODEL_NAMES = list(MODELS)
DISPLAY = {k: v[0] for k, v in MODELS.items()}


def build_model(name: str, pretrained: bool = True, img_size: int = 224) -> nn.Module:
    """A timm backbone with a fresh len(DISEASES)-way multi-label head."""
    _, timm_id, _ = MODELS[name]
    kwargs = {"img_size": img_size} if name.startswith("vit") else {}  # ViT has a fixed grid
    return timm.create_model(timm_id, pretrained=pretrained, num_classes=len(DISEASES),
                             **kwargs)


def default_lr(name: str) -> float:
    # The ViT gets a lower rate: transformers fine-tune less stably at high learning rates.
    return MODELS[name][2]
