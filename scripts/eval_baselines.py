"""Evaluate original checkpoint and zero-shot PlantVillage->PlantDoc baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from agroguard.data.datasets import (
    ManifestImageDataset,
    PlantVillageSubsetDataset,
    load_split_manifest,
)
from agroguard.data.taxonomy import PLANTDOC_CLASSES, PLANTDOC_ORDER_IN_PLANTVILLAGE
from agroguard.data.transforms import build_eval_transforms
from agroguard.evaluation.metrics import (
    collect_logits_and_labels,
    compute_classification_metrics,
    plot_confusion_matrix,
)
from agroguard.models.mobilenetv2 import (
    load_baseline_checkpoint,
    load_plantvillage_pretrained,
)
from agroguard.utils.reproducibility import resolve_device, seed_everything


def _summarize_metrics(m: dict) -> dict:
    return {
        "num_samples": m["num_samples"],
        "accuracy": round(m["accuracy"], 4),
        "macro_precision": round(m["macro_precision"], 4),
        "macro_recall": round(m["macro_recall"], 4),
        "macro_f1": round(m["macro_f1"], 4),
        "macro_f1_present": round(m["macro_f1_present"], 4),
        "weighted_f1": round(m["weighted_f1"], 4),
        "loss_nll": round(m["loss_nll"], 4),
    }


def main() -> None:
    seed_everything(42)
    device = resolve_device("auto")
    print("Device:", device)

    manifest = load_split_manifest(Path("results/plantdoc_splits.json"))
    pv_hf = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset")

    results = {}

    # 1. Original Chinmoy Deb checkpoint (plantdoc_mobilenetv2.pth)
    orig_model, orig_ckpt = load_baseline_checkpoint(
        Path("plantdoc_mobilenetv2.pth"), device=device
    )

    for split_name in ("val", "test"):
        ds = ManifestImageDataset(
            manifest["splits"][split_name],
            transform=build_eval_transforms(norm_mode="imagenet"),
        )
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
        logits, labels = collect_logits_and_labels(orig_model, loader, device)
        metrics = compute_classification_metrics(logits, labels, PLANTDOC_CLASSES)
        results[f"orig_ckpt_plantdoc_{split_name}_imagenet"] = _summarize_metrics(metrics)
        if split_name == "test":
            plot_confusion_matrix(
                np.array(metrics["confusion_matrix"]),
                PLANTDOC_CLASSES,
                Path("results/figures/cm_baseline_orig_ckpt_plantdoc_test.png"),
                title="Original Baseline Checkpoint (plantdoc_mobilenetv2.pth) — PlantDoc Test",
            )
            results["orig_ckpt_per_class_test"] = metrics["per_class"]

    # Evaluate original checkpoint backwards on PlantVillage test (domain forgetting check)
    pv_test_imagenet = PlantVillageSubsetDataset(
        pv_hf["test"],
        transform=build_eval_transforms(norm_mode="imagenet"),
    )
    pv_loader_img = DataLoader(pv_test_imagenet, batch_size=64, shuffle=False, num_workers=0)
    logits, labels = collect_logits_and_labels(orig_model, pv_loader_img, device)
    pv_metrics_orig = compute_classification_metrics(logits, labels, PLANTDOC_CLASSES)
    results["orig_ckpt_plantvillage_test_imagenet"] = _summarize_metrics(pv_metrics_orig)

    # 2. Zero-shot PlantVillage pretrained model under both normalizations
    pv_model = load_plantvillage_pretrained().to(device)
    pv_model.eval()

    for norm_mode in ("imagenet", "hf_mobilenet_v2"):
        # PlantDoc test
        pd_test_ds = ManifestImageDataset(
            manifest["splits"]["test"],
            transform=build_eval_transforms(norm_mode=norm_mode),
        )
        pd_loader = DataLoader(pd_test_ds, batch_size=64, shuffle=False, num_workers=0)
        pd_logits, pd_labels = collect_logits_and_labels(
            pv_model, pd_loader, device, logit_subset_indices=PLANTDOC_ORDER_IN_PLANTVILLAGE
        )
        pd_m = compute_classification_metrics(pd_logits, pd_labels, PLANTDOC_CLASSES)
        results[f"zeroshot_pv_to_plantdoc_test_{norm_mode}"] = _summarize_metrics(pd_m)

        # PlantVillage test (in-domain reference)
        pv_test_ds = PlantVillageSubsetDataset(
            pv_hf["test"],
            transform=build_eval_transforms(norm_mode=norm_mode),
        )
        pv_loader = DataLoader(pv_test_ds, batch_size=64, shuffle=False, num_workers=0)
        pv_logits, pv_labels = collect_logits_and_labels(
            pv_model, pv_loader, device, logit_subset_indices=PLANTDOC_ORDER_IN_PLANTVILLAGE
        )
        pv_m = compute_classification_metrics(pv_logits, pv_labels, PLANTDOC_CLASSES)
        results[f"zeroshot_pv_in_domain_test_{norm_mode}"] = _summarize_metrics(pv_m)

        if norm_mode == "hf_mobilenet_v2":
            plot_confusion_matrix(
                np.array(pd_m["confusion_matrix"]),
                PLANTDOC_CLASSES,
                Path("results/figures/cm_zeroshot_pv_to_plantdoc_hf_norm.png"),
                title="Zero-Shot PlantVillage → PlantDoc Test (HF [-1,1] Norm)",
            )

    Path("results").mkdir(parents=True, exist_ok=True)
    with Path("results/baseline_results.json").open("w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Baseline & Cross-Dataset Summary ===")
    for k, v in results.items():
        if k == "orig_ckpt_per_class_test":
            continue
        print(f"{k:46s} | acc={v['accuracy']:.4f} | mF1(all)={v['macro_f1']:.4f} | mF1(27)={v['macro_f1_present']:.4f} | wF1={v['weighted_f1']:.4f} | nll={v['loss_nll']:.4f}")


if __name__ == "__main__":
    main()
