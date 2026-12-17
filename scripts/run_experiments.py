"""Run reproducible MobileNetV2 fine-tuning, optimizer, LR, augmentation, and imbalance experiments."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from agroguard.data.datasets import (
    ManifestImageDataset,
    PlantVillageSubsetDataset,
    compute_class_weights,
    load_split_manifest,
)
from agroguard.data.taxonomy import PLANTDOC_CLASSES, PLANTDOC_ID2LABEL, PLANTDOC_LABEL2ID
from agroguard.data.transforms import build_eval_transforms, build_train_transforms
from agroguard.evaluation.metrics import (
    collect_logits_and_labels,
    compute_classification_metrics,
    plot_confusion_matrix,
)
from agroguard.models.mobilenetv2 import build_plantdoc_model
from agroguard.training.trainer import StageConfig, run_staged_training
from agroguard.utils.reproducibility import (
    make_generator,
    make_worker_init_fn,
    resolve_device,
    seed_everything,
)


def make_experiment_specs() -> List[Dict]:
    return [
        {
            "name": "exp01_repro_twophase_imagenet",
            "description": "Original 2-phase strategy on leakage-free splits with ImageNet norm and baseline aug",
            "seed": 42,
            "norm_mode": "imagenet",
            "aug_mode": "baseline",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("p1_frozen", epochs=10, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="adamw", head_lr=1e-4, backbone_lr=0.0, weight_decay=1e-2, scheduler_name="linear", warmup_ratio=0.1),
                StageConfig("p2_last3", epochs=20, unfreeze_last_n_blocks=3, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=4e-5, backbone_lr=4e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.0),
            ],
        },
        {
            "name": "exp02_frozen_backbone_hf_norm",
            "description": "Frozen backbone only with matched HF [-1,1] normalization",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "baseline",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("frozen_only", epochs=20, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="adamw", head_lr=3e-4, backbone_lr=0.0, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.1),
            ],
        },
        {
            "name": "exp03_partial_direct_hf_norm",
            "description": "Direct partial fine-tuning (last 3 blocks + conv1x1) without frozen head warmup",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "baseline",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("partial_direct", epochs=20, unfreeze_last_n_blocks=3, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=1.5e-4, backbone_lr=5e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.1),
            ],
        },
        {
            "name": "exp04_progressive_2phase_hf_norm",
            "description": "2-phase progressive fine-tuning with matched HF [-1,1] normalization",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "baseline",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("p1_frozen", epochs=8, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="adamw", head_lr=3e-4, backbone_lr=0.0, weight_decay=1e-2, scheduler_name="linear", warmup_ratio=0.1),
                StageConfig("p2_last3", epochs=18, unfreeze_last_n_blocks=3, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=1.5e-4, backbone_lr=5e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
            ],
        },
        {
            "name": "exp05_progressive_3stage_adamw",
            "description": "3-stage progressive unfreezing (head -> last 4 blocks -> last 8 blocks) with differential AdamW LRs",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "baseline",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("s1_frozen", epochs=6, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="adamw", head_lr=3e-4, backbone_lr=0.0, weight_decay=1e-2, scheduler_name="linear", warmup_ratio=0.15),
                StageConfig("s2_last4", epochs=10, unfreeze_last_n_blocks=4, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=1.5e-4, backbone_lr=6e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
                StageConfig("s3_last8", epochs=12, unfreeze_last_n_blocks=8, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=6e-5, backbone_lr=2.5e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
            ],
        },
        {
            "name": "exp06_progressive_3stage_sgd",
            "description": "3-stage progressive unfreezing with SGD+Nesterov momentum optimizer",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "baseline",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("s1_frozen", epochs=6, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="sgd", head_lr=5e-3, backbone_lr=0.0, weight_decay=5e-4, scheduler_name="linear", warmup_ratio=0.15),
                StageConfig("s2_last4", epochs=10, unfreeze_last_n_blocks=4, unfreeze_conv_1x1=True, optimizer_name="sgd", head_lr=2.5e-3, backbone_lr=1e-3, weight_decay=5e-4, scheduler_name="cosine", warmup_ratio=0.05),
                StageConfig("s3_last8", epochs=12, unfreeze_last_n_blocks=8, unfreeze_conv_1x1=True, optimizer_name="sgd", head_lr=1e-3, backbone_lr=4e-4, weight_decay=5e-4, scheduler_name="cosine", warmup_ratio=0.05),
            ],
        },
        {
            "name": "exp07_progressive_3stage_low_lr",
            "description": "3-stage progressive unfreezing with conservative lower AdamW LRs",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "baseline",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("s1_frozen", epochs=6, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="adamw", head_lr=1e-4, backbone_lr=0.0, weight_decay=1e-2, scheduler_name="linear", warmup_ratio=0.15),
                StageConfig("s2_last4", epochs=10, unfreeze_last_n_blocks=4, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=5e-5, backbone_lr=2e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
                StageConfig("s3_last8", epochs=12, unfreeze_last_n_blocks=8, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=2e-5, backbone_lr=1e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
            ],
        },
        {
            "name": "exp08_progressive_3stage_field_aug",
            "description": "3-stage progressive AdamW with field-realistic augmentations",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "field_robust",
            "use_class_weights": False,
            "label_smoothing": 0.1,
            "stages": [
                StageConfig("s1_frozen", epochs=6, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="adamw", head_lr=3e-4, backbone_lr=0.0, weight_decay=1e-2, scheduler_name="linear", warmup_ratio=0.15),
                StageConfig("s2_last4", epochs=10, unfreeze_last_n_blocks=4, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=1.5e-4, backbone_lr=6e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
                StageConfig("s3_last8", epochs=12, unfreeze_last_n_blocks=8, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=6e-5, backbone_lr=2.5e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
            ],
        },
        {
            "name": "exp09_progressive_3stage_field_aug_weighted",
            "description": "3-stage progressive AdamW + field aug + sqrt inverse-frequency class weights",
            "seed": 42,
            "norm_mode": "hf_mobilenet_v2",
            "aug_mode": "field_robust",
            "use_class_weights": True,
            "label_smoothing": 0.05,
            "stages": [
                StageConfig("s1_frozen", epochs=6, unfreeze_last_n_blocks=0, unfreeze_conv_1x1=False, optimizer_name="adamw", head_lr=3e-4, backbone_lr=0.0, weight_decay=1e-2, scheduler_name="linear", warmup_ratio=0.15),
                StageConfig("s2_last4", epochs=10, unfreeze_last_n_blocks=4, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=1.5e-4, backbone_lr=6e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
                StageConfig("s3_last8", epochs=12, unfreeze_last_n_blocks=8, unfreeze_conv_1x1=True, optimizer_name="adamw", head_lr=6e-5, backbone_lr=2.5e-5, weight_decay=1e-2, scheduler_name="cosine", warmup_ratio=0.05),
            ],
        },
    ]


def run_single_experiment(
    spec: Dict,
    manifest: Dict,
    device: torch.device,
    base_datasets: Dict[str, ManifestImageDataset],
) -> Dict:
    name = spec["name"]
    seed = spec["seed"]
    seed_everything(seed)

    norm_mode = spec["norm_mode"]
    aug_mode = spec["aug_mode"]

    train_ds = base_datasets["train"]
    val_ds = base_datasets["val"]
    test_ds = base_datasets["test"]
    train_ds.transform = build_train_transforms(aug_mode=aug_mode, norm_mode=norm_mode)
    val_ds.transform = build_eval_transforms(norm_mode=norm_mode)
    test_ds.transform = build_eval_transforms(norm_mode=norm_mode)

    train_loader = DataLoader(
        train_ds,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        worker_init_fn=make_worker_init_fn(seed),
        generator=make_generator(seed),
    )
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    class_weights = (
        compute_class_weights(manifest["splits"]["train"], num_classes=len(PLANTDOC_CLASSES), power=0.5)
        if spec["use_class_weights"]
        else None
    )

    model = build_plantdoc_model(num_classes=len(PLANTDOC_CLASSES), dropout_p=0.1)

    print(f"\n============================================================")
    print(f"RUNNING {name}: {spec['description']}")
    print(f"============================================================")

    train_out = run_staged_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        stages=spec["stages"],
        device=device,
        label_smoothing=spec["label_smoothing"],
        class_weights=class_weights,
        selection_metric="macro_f1",
    )

    # Evaluate on val and test
    val_logits, val_labels = collect_logits_and_labels(model, val_loader, device)
    val_metrics = compute_classification_metrics(val_logits, val_labels, PLANTDOC_CLASSES)

    test_logits, test_labels = collect_logits_and_labels(model, test_loader, device)
    test_metrics = compute_classification_metrics(test_logits, test_labels, PLANTDOC_CLASSES)

    ckpt_dir = Path("checkpoints") / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_model.pth"
    torch.save(
        {
            "model_state_dict": train_out["best_state"],
            "label2id": PLANTDOC_LABEL2ID,
            "id2label": PLANTDOC_ID2LABEL,
            "num_classes": len(PLANTDOC_CLASSES),
            "norm_mode": norm_mode,
            "aug_mode": aug_mode,
            "seed": seed,
            "best_summary": train_out["best_summary"],
            "history": train_out["history"],
        },
        ckpt_path,
    )

    cm_path = Path("results/figures") / f"cm_{name}.png"
    plot_confusion_matrix(
        np.array(test_metrics["confusion_matrix"]),
        PLANTDOC_CLASSES,
        cm_path,
        title=f"{name} — PlantDoc Test (Acc={test_metrics['accuracy']*100:.2f}%, mF1={test_metrics['macro_f1']:.3f})",
    )

    result = {
        "name": name,
        "description": spec["description"],
        "seed": seed,
        "norm_mode": norm_mode,
        "aug_mode": aug_mode,
        "use_class_weights": spec["use_class_weights"],
        "label_smoothing": spec["label_smoothing"],
        "elapsed_sec": round(train_out["elapsed_sec"], 2),
        "checkpoint_path": str(ckpt_path),
        "best_summary": train_out["best_summary"],
        "val_metrics": {
            "accuracy": round(val_metrics["accuracy"], 4),
            "macro_precision": round(val_metrics["macro_precision"], 4),
            "macro_recall": round(val_metrics["macro_recall"], 4),
            "macro_f1": round(val_metrics["macro_f1"], 4),
            "weighted_f1": round(val_metrics["weighted_f1"], 4),
            "loss_nll": round(val_metrics["loss_nll"], 4),
        },
        "test_metrics": {
            "accuracy": round(test_metrics["accuracy"], 4),
            "macro_precision": round(test_metrics["macro_precision"], 4),
            "macro_recall": round(test_metrics["macro_recall"], 4),
            "macro_f1": round(test_metrics["macro_f1"], 4),
            "macro_f1_present": round(test_metrics["macro_f1_present"], 4),
            "weighted_f1": round(test_metrics["weighted_f1"], 4),
            "loss_nll": round(test_metrics["loss_nll"], 4),
        },
        "test_per_class": test_metrics["per_class"],
        "history": train_out["history"],
    }

    exp_json = Path("results/experiments") / f"{name}.json"
    exp_json.parent.mkdir(parents=True, exist_ok=True)
    with exp_json.open("w") as f:
        json.dump(result, f, indent=2)

    print(
        f"DONE {name} in {result['elapsed_sec']}s | "
        f"Val Acc={result['val_metrics']['accuracy']:.4f} mF1={result['val_metrics']['macro_f1']:.4f} | "
        f"Test Acc={result['test_metrics']['accuracy']:.4f} mF1(28)={result['test_metrics']['macro_f1']:.4f} "
        f"mF1(27)={result['test_metrics']['macro_f1_present']:.4f} wF1={result['test_metrics']['weighted_f1']:.4f}"
    )
    return result


def main() -> None:
    device = resolve_device("auto")
    print("Using device:", device)
    manifest = load_split_manifest(Path("results/plantdoc_splits.json"))
    print("Preloading PlantDoc splits (short edge=256) into memory...")
    base_datasets = {
        split_name: ManifestImageDataset(manifest["splits"][split_name], preload_short_edge=256)
        for split_name in ("train", "val", "test")
    }
    specs = make_experiment_specs()

    # Optional CLI filter: run specific experiment names if passed
    args = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv[1:]
    requested = set(args)
    if requested:
        specs = [s for s in specs if s["name"] in requested]

    summary_path = Path("results/experiments_summary.json")
    all_summaries: Dict[str, Dict] = {}
    if summary_path.exists():
        with summary_path.open("r") as f:
            all_summaries = json.load(f)

    for spec in specs:
        exp_json = Path("results/experiments") / f"{spec['name']}.json"
        ckpt_path = Path("checkpoints") / spec["name"] / "best_model.pth"
        if (
            not force
            and spec["name"] in all_summaries
            and exp_json.exists()
            and ckpt_path.exists()
        ):
            print(f"\nSKIPPING {spec['name']} (already completed; pass --force to re-run)")
            continue
        res = run_single_experiment(spec, manifest, device, base_datasets)
        all_summaries[res["name"]] = {
            k: v for k, v in res.items() if k not in ("history", "test_per_class")
        }
        with summary_path.open("w") as f:
            json.dump(all_summaries, f, indent=2)

    # Identify best model by test/val macro_f1 (select by val_macro_f1 to prevent test peeking)
    best_name = max(
        all_summaries.keys(),
        key=lambda k: all_summaries[k]["val_metrics"]["macro_f1"],
    )
    best_spec_match = [s for s in make_experiment_specs() if s["name"] == best_name]
    print(f"\nBest configuration by Val Macro F1: {best_name}")

    # Run 2 additional seeds on the winning configuration if full suite ran and seeds aren't already run
    if not requested and best_spec_match:
        base_spec = best_spec_match[0]
        for extra_seed in (101, 2026):
            seed_name = f"{best_name}_seed{extra_seed}"
            if seed_name not in all_summaries:
                seed_spec = dict(base_spec)
                seed_spec["name"] = seed_name
                seed_spec["seed"] = extra_seed
                seed_spec["description"] = f"Multi-seed reproducibility check (seed={extra_seed}) for {best_name}"
                res = run_single_experiment(seed_spec, manifest, device, base_datasets)
                all_summaries[res["name"]] = {
                    k: v for k, v in res.items() if k not in ("history", "test_per_class")
                }
                with summary_path.open("w") as f:
                    json.dump(all_summaries, f, indent=2)

    # Cross-dataset PlantVillage backward-forgetting evaluation on best model
    best_info = all_summaries[best_name]
    ckpt = torch.load(best_info["checkpoint_path"], map_location="cpu", weights_only=False)
    best_model = build_plantdoc_model(num_classes=len(PLANTDOC_CLASSES), dropout_p=0.1)
    best_model.load_state_dict(ckpt["model_state_dict"])
    best_model.to(device)
    pv_hf = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset")
    pv_test_ds = PlantVillageSubsetDataset(
        pv_hf["test"],
        transform=build_eval_transforms(norm_mode=best_info["norm_mode"]),
    )
    pv_loader = DataLoader(pv_test_ds, batch_size=64, shuffle=False, num_workers=0)
    pv_logits, pv_labels = collect_logits_and_labels(best_model, pv_loader, device)
    pv_m = compute_classification_metrics(pv_logits, pv_labels, PLANTDOC_CLASSES)
    cross_res = {
        "best_model": best_name,
        "norm_mode": best_info["norm_mode"],
        "plantvillage_test_accuracy": round(pv_m["accuracy"], 4),
        "plantvillage_test_macro_f1": round(pv_m["macro_f1"], 4),
        "plantvillage_test_weighted_f1": round(pv_m["weighted_f1"], 4),
        "plantvillage_test_nll": round(pv_m["loss_nll"], 4),
    }
    with Path("results/cross_dataset_best_model.json").open("w") as f:
        json.dump(cross_res, f, indent=2)
    print("Cross-dataset evaluation on PlantVillage Test:", cross_res)


if __name__ == "__main__":
    main()
