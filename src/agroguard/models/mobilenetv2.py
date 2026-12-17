"""MobileNetV2 factory, baseline checkpoint loader, and progressive unfreezing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import MobileNetV2Config, MobileNetV2ForImageClassification

from agroguard.data.taxonomy import PLANTDOC_CLASSES

PRETRAINED_PLANTVILLAGE_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"


def build_plantdoc_architecture(
    num_classes: int = len(PLANTDOC_CLASSES),
    dropout_p: float = 0.1,
) -> MobileNetV2ForImageClassification:
    """Instantiate the MobileNetV2 + 3-layer MLP architecture offline without downloading weights."""
    cfg = MobileNetV2Config(
        num_labels=num_classes,
        classifier_dropout_prob=dropout_p,
        depth_divisible_by=8,
        depth_multiplier=1.0,
        expand_ratio=6,
        finegrained_output=True,
        first_layer_is_expansion=True,
        hidden_act="relu6",
        image_size=224,
        layer_norm_eps=0.001,
        min_depth=8,
        num_channels=3,
        output_stride=32,
        tf_padding=True,
    )
    model = MobileNetV2ForImageClassification(cfg)
    model.dropout.p = dropout_p
    in_features = (
        model.classifier[-1].in_features
        if isinstance(model.classifier, nn.Sequential)
        else model.classifier.in_features
    )
    model.classifier = build_classifier_head(in_features, num_classes, dropout_p=dropout_p)
    return model


def build_classifier_head(in_features: int, num_classes: int, dropout_p: float = 0.1) -> nn.Sequential:
    """Build the 3-layer MLP head matching the original repository architecture."""
    head = nn.Sequential(
        nn.Linear(in_features, 640),
        nn.ReLU(),
        nn.Linear(640, 320),
        nn.Dropout(p=dropout_p),
        nn.ReLU(),
        nn.Linear(320, num_classes),
    )
    for layer in head:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return head


def load_plantvillage_pretrained(
    model_id: str = PRETRAINED_PLANTVILLAGE_ID,
) -> MobileNetV2ForImageClassification:
    """Load the original 38-class PlantVillage MobileNetV2 checkpoint from HuggingFace."""
    return MobileNetV2ForImageClassification.from_pretrained(model_id)


def build_plantdoc_model(
    num_classes: int = len(PLANTDOC_CLASSES),
    dropout_p: float = 0.1,
    model_id: str = PRETRAINED_PLANTVILLAGE_ID,
) -> MobileNetV2ForImageClassification:
    """Create a MobileNetV2 model initialized from PlantVillage with custom 28-class head."""
    model = MobileNetV2ForImageClassification.from_pretrained(
        model_id,
        ignore_mismatched_sizes=True,
    )
    model.dropout.p = dropout_p
    in_features = (
        model.classifier[-1].in_features
        if isinstance(model.classifier, nn.Sequential)
        else model.classifier.in_features
    )
    model.classifier = build_classifier_head(in_features, num_classes, dropout_p=dropout_p)
    model.config.num_labels = num_classes
    return model


def load_baseline_checkpoint(
    ckpt_path: Path,
    model_id: str = PRETRAINED_PLANTVILLAGE_ID,
    device: torch.device = torch.device("cpu"),
) -> Tuple[MobileNetV2ForImageClassification, Dict]:
    """Load Chinmoy Deb's original plantdoc_mobilenetv2.pth or an AgroGuard checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    num_classes = int(ckpt.get("num_classes", len(PLANTDOC_CLASSES)))
    model = build_plantdoc_architecture(num_classes=num_classes, dropout_p=0.1)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def configure_trainable_layers(
    model: MobileNetV2ForImageClassification,
    unfreeze_last_n_blocks: int = 0,
    unfreeze_conv_1x1: bool = False,
) -> Tuple[int, int]:
    """Freeze backbone selectively while keeping classifier trainable.

    Returns:
        (trainable_params, total_params)
    """
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    blocks = list(model.mobilenet_v2.layer)
    if unfreeze_last_n_blocks > 0:
        for block in blocks[-unfreeze_last_n_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    if unfreeze_conv_1x1 and hasattr(model.mobilenet_v2, "conv_1x1"):
        for param in model.mobilenet_v2.conv_1x1.parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def build_differential_param_groups(
    model: MobileNetV2ForImageClassification,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float = 1e-2,
) -> List[Dict]:
    """Separate classifier head and unfrozen backbone parameters with differential LRs."""
    backbone_params = [
        p for p in model.mobilenet_v2.parameters() if p.requires_grad
    ]
    head_params = [
        p for p in model.classifier.parameters() if p.requires_grad
    ]
    groups = []
    if backbone_params:
        groups.append(
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay}
        )
    if head_params:
        groups.append(
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay}
        )
    return groups


def set_frozen_bn_eval(module: nn.Module) -> None:
    """Keep BatchNorm2d layers with frozen parameters in eval() mode during training."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()
