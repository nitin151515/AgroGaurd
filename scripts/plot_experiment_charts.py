"""Generate publication-quality experiment comparison and per-class delta figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agroguard.data.taxonomy import PLANTDOC_CLASSES


def main() -> None:
    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with Path("results/baseline_results.json").open("r") as f:
        baselines = json.load(f)
    with Path("results/experiments_summary.json").open("r") as f:
        summaries = json.load(f)

    # 1. Experiment Comparison Bar Chart (Accuracy, Macro F1, Weighted F1)
    primary = [v for k, v in summaries.items() if "_seed" not in k]
    labels = ["Baseline\n(orig ckpt)", "Zero-Shot\nPV->PD (HF)"] + [
        r["name"].replace("exp", "E").replace("_hf_norm", "").replace("_progressive_3stage", " 3Stg")
        for r in primary
    ]
    accs = [
        baselines["orig_ckpt_plantdoc_test_imagenet"]["accuracy"] * 100,
        baselines["zeroshot_pv_to_plantdoc_test_hf_mobilenet_v2"]["accuracy"] * 100,
    ] + [r["test_metrics"]["accuracy"] * 100 for r in primary]

    mf1s = [
        baselines["orig_ckpt_plantdoc_test_imagenet"]["macro_f1"] * 100,
        baselines["zeroshot_pv_to_plantdoc_test_hf_mobilenet_v2"]["macro_f1"] * 100,
    ] + [r["test_metrics"]["macro_f1"] * 100 for r in primary]

    wf1s = [
        baselines["orig_ckpt_plantdoc_test_imagenet"]["weighted_f1"] * 100,
        baselines["zeroshot_pv_to_plantdoc_test_hf_mobilenet_v2"]["weighted_f1"] * 100,
    ] + [r["test_metrics"]["weighted_f1"] * 100 for r in primary]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.bar(x - w, accs, width=w, label="Test Accuracy (%)", color="#0f766e")
    ax.bar(x, mf1s, width=w, label="Macro F1 (%)", color="#2563eb")
    ax.bar(x + w, wf1s, width=w, label="Weighted F1 (%)", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_title("PlantDoc Test Performance Across Baselines & Fine-Tuning Experiments", fontsize=13)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "experiments_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Best Model vs Baseline Per-Class F1 Comparison
    best_name = max(
        [r["name"] for r in primary],
        key=lambda n: summaries[n]["val_metrics"]["macro_f1"],
    )
    with (Path("results/experiments") / f"{best_name}.json").open("r") as f:
        best_detail = json.load(f)

    base_pc = baselines["orig_ckpt_per_class_test"]
    best_pc = best_detail["test_per_class"]

    cls_names = [c for c in PLANTDOC_CLASSES if base_pc[c]["support"] > 0]
    base_f1 = [base_pc[c]["f1-score"] for c in cls_names]
    best_f1 = [best_pc[c]["f1-score"] for c in cls_names]

    y = np.arange(len(cls_names))
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.barh(y - 0.18, base_f1, height=0.36, label="Original Baseline", color="#94a3b8")
    ax.barh(y + 0.18, best_f1, height=0.36, label=f"AgroGuard ({best_name})", color="#0f766e")
    ax.set_yticks(y)
    ax.set_yticklabels(cls_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Test F1 Score")
    ax.set_title("Per-Class PlantDoc Test F1: Baseline vs. AgroGuard Best", fontsize=12)
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "per_class_f1_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Training Curve for Best Model vs Exp01
    with Path("results/experiments/exp01_repro_twophase_imagenet.json").open("r") as f:
        exp01 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for run, label, color in [
        (exp01, "Exp01 (Baseline ImageNet Norm)", "#64748b"),
        (best_detail, f"Best ({best_name})", "#0f766e"),
    ]:
        eps = [h["global_epoch"] for h in run["history"]]
        axes[0].plot(eps, [h["val_acc"] * 100 for h in run["history"]], label=label, color=color, marker=".")
        axes[1].plot(eps, [h["val_macro_f1"] * 100 for h in run["history"]], label=label, color=color, marker=".")

    axes[0].set_title("Validation Accuracy (%)")
    axes[1].set_title("Validation Macro F1 (%)")
    for ax in axes:
        ax.set_xlabel("Global Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "training_curves_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved comparison figures to results/figures/")


if __name__ == "__main__":
    main()
