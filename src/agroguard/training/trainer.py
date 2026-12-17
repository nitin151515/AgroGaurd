"""Modular multi-stage trainer for MobileNetV2 transfer learning."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import (
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from agroguard.models.mobilenetv2 import (
    build_differential_param_groups,
    configure_trainable_layers,
    set_frozen_bn_eval,
)


@dataclass
class StageConfig:
    """Configuration for one fine-tuning phase."""

    name: str
    epochs: int
    unfreeze_last_n_blocks: int = 0
    unfreeze_conv_1x1: bool = False
    optimizer_name: str = "adamw"
    head_lr: float = 1e-4
    backbone_lr: float = 4e-5
    weight_decay: float = 1e-2
    momentum: float = 0.9
    scheduler_name: str = "cosine"
    warmup_ratio: float = 0.1


def _build_optimizer(param_groups: List[Dict], stage: StageConfig) -> optim.Optimizer:
    name = stage.optimizer_name.lower()
    if name == "adamw":
        return optim.AdamW(param_groups, betas=(0.9, 0.999))
    if name == "sgd":
        return optim.SGD(param_groups, momentum=stage.momentum, nesterov=True)
    raise ValueError(f"Unsupported optimizer '{stage.optimizer_name}'")


def _build_scheduler(optimizer: optim.Optimizer, stage: StageConfig, total_steps: int):
    warmup_steps = int(round(stage.warmup_ratio * total_steps))
    if stage.scheduler_name == "linear":
        return get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
    if stage.scheduler_name == "cosine":
        return get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
    raise ValueError(f"Unsupported scheduler '{stage.scheduler_name}'")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    grad_clip_norm: float = 1.0,
) -> Tuple[float, float]:
    model.train()
    set_frozen_bn_eval(model)

    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch in loader:
        pv = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(pv).logits
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=grad_clip_norm,
            )

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += float(loss.item())
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(loader))
    acc = float(accuracy_score(all_labels, all_preds))
    return avg_loss, acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    present_labels: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch in loader:
        pv = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        logits = model(pv).logits
        loss = criterion(logits, labels)
        total_loss += float(loss.item())
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(loader))
    acc = float(accuracy_score(all_labels, all_preds))
    _, _, w_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    eval_labels = (
        list(present_labels)
        if present_labels is not None
        else sorted(set(all_labels))
    )
    _, _, m_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=eval_labels, average="macro", zero_division=0
    )
    return {
        "loss": avg_loss,
        "acc": acc,
        "weighted_f1": float(w_f1),
        "macro_f1": float(m_f1),
    }


def run_staged_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    stages: Sequence[StageConfig],
    device: torch.device,
    label_smoothing: float = 0.1,
    class_weights: Optional[torch.Tensor] = None,
    selection_metric: str = "macro_f1",
    grad_clip_norm: float = 1.0,
) -> Dict:
    """Execute multi-stage transfer learning and restore the best validation checkpoint."""
    model.to(device)
    weight_tensor = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()  # unweighted clean NLL for validation comparison

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_summary: Dict = {}
    history: List[Dict] = []

    t_start = time.perf_counter()
    global_epoch = 0

    for stage_idx, stage in enumerate(stages, start=1):
        # Load the best weights achieved so far before advancing to the next stage
        model.load_state_dict(best_state)
        trainable_params, total_params = configure_trainable_layers(
            model,
            unfreeze_last_n_blocks=stage.unfreeze_last_n_blocks,
            unfreeze_conv_1x1=stage.unfreeze_conv_1x1,
        )
        param_groups = build_differential_param_groups(
            model,
            head_lr=stage.head_lr,
            backbone_lr=stage.backbone_lr,
            weight_decay=stage.weight_decay,
        )
        optimizer = _build_optimizer(param_groups, stage)
        total_steps = max(1, len(train_loader) * stage.epochs)
        scheduler = _build_scheduler(optimizer, stage, total_steps)

        print(
            f"\n--- Stage {stage_idx}: {stage.name} | epochs={stage.epochs} "
            f"| trainable={trainable_params:,}/{total_params:,} "
            f"| opt={stage.optimizer_name} head_lr={stage.head_lr} backbone_lr={stage.backbone_lr} ---"
        )

        for ep in range(1, stage.epochs + 1):
            global_epoch += 1
            tr_loss, tr_acc = train_one_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                criterion,
                device,
                grad_clip_norm=grad_clip_norm,
            )
            val_stats = evaluate_epoch(model, val_loader, val_criterion, device)
            score = val_stats[selection_metric]

            is_best = score > best_score
            if is_best:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())
                best_summary = {
                    "best_epoch": global_epoch,
                    "best_stage": stage.name,
                    "best_val_acc": val_stats["acc"],
                    "best_val_macro_f1": val_stats["macro_f1"],
                    "best_val_weighted_f1": val_stats["weighted_f1"],
                    "best_val_loss": val_stats["loss"],
                }

            rec = {
                "global_epoch": global_epoch,
                "stage": stage.name,
                "stage_epoch": ep,
                "tr_loss": tr_loss,
                "tr_acc": tr_acc,
                "val_loss": val_stats["loss"],
                "val_acc": val_stats["acc"],
                "val_macro_f1": val_stats["macro_f1"],
                "val_weighted_f1": val_stats["weighted_f1"],
                "is_best": is_best,
            }
            history.append(rec)
            marker = " *" if is_best else ""
            print(
                f"  Ep {ep:02d}/{stage.epochs:02d} (G{global_epoch:02d}) | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
                f"val_loss={val_stats['loss']:.4f} val_acc={val_stats['acc']:.4f} "
                f"val_mF1={val_stats['macro_f1']:.4f} val_wF1={val_stats['weighted_f1']:.4f}{marker}"
            )

    elapsed = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    return {
        "best_state": best_state,
        "best_summary": best_summary,
        "history": history,
        "elapsed_sec": elapsed,
    }
