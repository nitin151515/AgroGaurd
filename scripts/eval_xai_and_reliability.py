"""Evaluate Grad-CAM explainability, Temperature Scaling calibration, abstention, and corruption robustness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader

from agroguard.calibration.temperature import (
    TemperatureScaler,
    compute_calibration_metrics,
    evaluate_risk_coverage,
    plot_reliability_diagram,
)
from agroguard.data.datasets import (
    ManifestImageDataset,
    PlantVillageSubsetDataset,
    load_split_manifest,
)
from agroguard.data.taxonomy import PLANTDOC_CLASSES
from agroguard.data.transforms import apply_corruption, build_eval_transforms
from agroguard.evaluation.metrics import (
    collect_logits_and_labels,
    compute_classification_metrics,
)
from agroguard.models.mobilenetv2 import build_plantdoc_model, load_baseline_checkpoint
from agroguard.utils.reproducibility import resolve_device, seed_everything
from agroguard.xai.gradcam import GradCAM, compute_saliency_diagnostics, overlay_heatmap


def _eval_corrupted_test(
    model: torch.nn.Module,
    test_entries: List[Dict],
    norm_mode: str,
    device: torch.device,
    temperature: float,
) -> List[Dict]:
    eval_tf = build_eval_transforms(norm_mode=norm_mode)
    corruptions = [
        ("clean", 0),
        ("gaussian_blur", 1),
        ("gaussian_blur", 2),
        ("gaussian_blur", 3),
        ("brightness_dark", 1),
        ("brightness_dark", 2),
        ("brightness_dark", 3),
        ("brightness_bright", 1),
        ("brightness_bright", 2),
        ("brightness_bright", 3),
        ("gaussian_noise", 1),
        ("gaussian_noise", 2),
        ("gaussian_noise", 3),
    ]

    model.eval()
    rows: List[Dict] = []
    for c_type, sev in corruptions:
        tensors = []
        labels = []
        for idx, entry in enumerate(test_entries):
            with Image.open(entry["path"]) as img:
                degraded = apply_corruption(img, c_type, severity=sev, seed=1000 + idx)
            tensors.append(eval_tf(degraded))
            labels.append(int(entry["label_id"]))

        x = torch.stack(tensors)
        y = np.asarray(labels, dtype=np.int64)
        logits_chunks = []
        with torch.no_grad():
            for i in range(0, len(x), 64):
                logits_chunks.append(model(x[i : i + 64].to(device)).logits.cpu().numpy())
        logits = np.concatenate(logits_chunks, axis=0)
        m = compute_classification_metrics(logits, y, PLANTDOC_CLASSES)
        cal_m = compute_calibration_metrics(logits, y, temperature=temperature)
        probs = torch.softmax(torch.from_numpy(logits) / temperature, dim=1).numpy()
        abstain_rate = float(np.mean(np.max(probs, axis=1) < 0.45))
        rows.append(
            {
                "corruption": c_type,
                "severity": sev,
                "accuracy": round(m["accuracy"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "weighted_f1": round(m["weighted_f1"], 4),
                "ece": cal_m["ece"],
                "nll": cal_m["nll"],
                "abstention_rate_at_0.45": round(abstain_rate, 4),
            }
        )
    return rows


def _plot_corruption_curves(
    base_rows: List[Dict],
    agro_rows: List[Dict],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    families = ["gaussian_blur", "brightness_dark", "brightness_bright", "gaussian_noise"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)

    base_clean = [r for r in base_rows if r["corruption"] == "clean"][0]["accuracy"]
    agro_clean = [r for r in agro_rows if r["corruption"] == "clean"][0]["accuracy"]

    for ax, fam in zip(axes, families):
        b_pts = [base_clean] + [r["accuracy"] for r in base_rows if r["corruption"] == fam]
        a_pts = [agro_clean] + [r["accuracy"] for r in agro_rows if r["corruption"] == fam]
        sevs = [0, 1, 2, 3]
        ax.plot(sevs, [v * 100 for v in b_pts], marker="o", label="Baseline", color="#64748b")
        ax.plot(sevs, [v * 100 for v in a_pts], marker="s", label="AgroGuard Best", color="#0f766e")
        ax.set_title(fam.replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("Severity (0=Clean)")
        ax.set_xticks(sevs)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("PlantDoc Test Accuracy (%)")
    axes[0].legend(fontsize=8)
    plt.suptitle("Robustness Under Real-World Visual Corruptions", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _run_gradcam_study(
    base_model: torch.nn.Module,
    agro_model: torch.nn.Module,
    agro_norm: str,
    test_entries: List[Dict],
    pv_hf_test,
    device: torch.device,
) -> Dict:
    base_tf = build_eval_transforms(norm_mode="imagenet")
    agro_tf = build_eval_transforms(norm_mode=agro_norm)

    base_cam = GradCAM(base_model)
    agro_cam = GradCAM(agro_model)

    # Sample up to 40 PlantDoc test images evenly across classes
    sample_entries = test_entries[:: max(1, len(test_entries) // 40)][:40]
    base_diags: List[Dict] = []
    agro_diags_correct: List[Dict] = []
    agro_diags_wrong: List[Dict] = []

    grid_items = []
    for idx, entry in enumerate(sample_entries):
        with Image.open(entry["path"]) as img:
            rgb = img.convert("RGB")
        true_lbl = int(entry["label_id"])

        xb = base_tf(rgb).unsqueeze(0).to(device)
        xa = agro_tf(rgb).unsqueeze(0).to(device)

        h_b, pred_b, _ = base_cam.generate(xb)
        d_b = compute_saliency_diagnostics(base_model, xb, h_b, pred_b, steps=4)
        base_diags.append(d_b)

        h_a, pred_a, _ = agro_cam.generate(xa)
        d_a = compute_saliency_diagnostics(agro_model, xa, h_a, pred_a, steps=4)
        if pred_a == true_lbl:
            agro_diags_correct.append(d_a)
        else:
            agro_diags_wrong.append(d_a)

        if len(grid_items) < 6:
            disp = rgb.resize((224, 224))
            grid_items.append(
                {
                    "orig": disp,
                    "base_ov": overlay_heatmap(disp, h_b, alpha=0.45),
                    "agro_ov": overlay_heatmap(disp, h_a, alpha=0.45),
                    "true_name": PLANTDOC_CLASSES[true_lbl],
                    "base_pred": PLANTDOC_CLASSES[pred_b],
                    "agro_pred": PLANTDOC_CLASSES[pred_a],
                }
            )

    # Also measure Grad-CAM attention concentration on 40 PlantVillage images (controlled lab background)
    pv_ds = PlantVillageSubsetDataset(pv_hf_test, transform=agro_tf, max_samples_per_class=2, seed=42)
    pv_diags: List[Dict] = []
    for i in range(min(40, len(pv_ds))):
        item = pv_ds[i]
        xpv = item["pixel_values"].unsqueeze(0).to(device)
        h_pv, pred_pv, _ = agro_cam.generate(xpv)
        pv_diags.append(compute_saliency_diagnostics(agro_model, xpv, h_pv, pred_pv, steps=4))

    base_cam.close()
    agro_cam.close()

    # Plot Grad-CAM comparison grid
    fig, axes = plt.subplots(len(grid_items), 3, figsize=(11, 3.2 * len(grid_items)))
    for r, g in enumerate(grid_items):
        axes[r, 0].imshow(g["orig"])
        axes[r, 0].set_title(f"True: {g['true_name']}", fontsize=8)
        axes[r, 1].imshow(g["base_ov"])
        axes[r, 1].set_title(f"Baseline: {g['base_pred']}", fontsize=8)
        axes[r, 2].imshow(g["agro_ov"])
        axes[r, 2].set_title(f"AgroGuard: {g['agro_pred']}", fontsize=8)
        for c in range(3):
            axes[r, c].axis("off")
    plt.suptitle("Grad-CAM Spatial Attribution: Baseline vs. AgroGuard on PlantDoc", fontsize=12)
    plt.tight_layout()
    fig.savefig(Path("results/figures/gradcam_comparison.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    def _agg(rows: List[Dict]) -> Dict:
        if not rows:
            return {"count": 0}
        return {
            "count": len(rows),
            "mean_center_to_border_ratio": round(float(np.mean([r["center_to_border_ratio"] for r in rows])), 4),
            "mean_deletion_auc_0_50": round(float(np.mean([r["deletion_auc_0_50"] for r in rows])), 4),
            "mean_prob_drop_at_20pct": round(float(np.mean([r["prob_drop_at_20pct_deletion"] for r in rows])), 4),
        }

    return {
        "plantdoc_baseline": _agg(base_diags),
        "plantdoc_agroguard_all": _agg(agro_diags_correct + agro_diags_wrong),
        "plantdoc_agroguard_correct": _agg(agro_diags_correct),
        "plantdoc_agroguard_wrong": _agg(agro_diags_wrong),
        "plantvillage_agroguard": _agg(pv_diags),
    }


def main() -> None:
    seed_everything(42)
    device = resolve_device("auto")
    manifest = load_split_manifest(Path("results/plantdoc_splits.json"))

    with Path("results/experiments_summary.json").open("r") as f:
        summaries = json.load(f)

    # Select winning model strictly by validation macro F1 (exclude multi-seed suffix duplicates)
    primary_runs = {
        k: v for k, v in summaries.items() if "_seed" not in k
    }
    best_name = max(primary_runs.keys(), key=lambda k: primary_runs[k]["val_metrics"]["macro_f1"])
    best_info = primary_runs[best_name]
    best_norm = best_info["norm_mode"]
    print(f"Selected best model for XAI & Reliability: {best_name} (norm={best_norm})")

    ckpt = torch.load(best_info["checkpoint_path"], map_location="cpu", weights_only=False)
    agro_model = build_plantdoc_model(num_classes=len(PLANTDOC_CLASSES), dropout_p=0.1)
    agro_model.load_state_dict(ckpt["model_state_dict"])
    agro_model.to(device).eval()

    base_model, _ = load_baseline_checkpoint(Path("plantdoc_mobilenetv2.pth"), device=device)

    # 1. Calibration (Temperature Scaling)
    val_ds = ManifestImageDataset(manifest["splits"]["val"], transform=build_eval_transforms(norm_mode=best_norm))
    test_ds = ManifestImageDataset(manifest["splits"]["test"], transform=build_eval_transforms(norm_mode=best_norm))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    val_logits, val_labels = collect_logits_and_labels(agro_model, val_loader, device)
    test_logits, test_labels = collect_logits_and_labels(agro_model, test_loader, device)

    scaler = TemperatureScaler()
    opt_temp = scaler.fit(val_logits, val_labels)

    uncal_test = compute_calibration_metrics(test_logits, test_labels, temperature=1.0)
    cal_test = compute_calibration_metrics(test_logits, test_labels, temperature=opt_temp)
    plot_reliability_diagram(uncal_test, cal_test, Path("results/figures/reliability_diagram.png"))

    cal_probs = torch.softmax(torch.from_numpy(test_logits) / opt_temp, dim=1).numpy()
    risk_cov = evaluate_risk_coverage(cal_probs, test_labels)

    # Also compute baseline calibration on PlantDoc test
    base_test_ds = ManifestImageDataset(manifest["splits"]["test"], transform=build_eval_transforms(norm_mode="imagenet"))
    base_test_loader = DataLoader(base_test_ds, batch_size=64, shuffle=False, num_workers=0)
    base_logits, base_labels = collect_logits_and_labels(base_model, base_test_loader, device)
    base_cal = compute_calibration_metrics(base_logits, base_labels, temperature=1.0)

    # Save production model bundle metadata
    prod_dir = Path("checkpoints/agroguard_production")
    prod_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": ckpt["model_state_dict"],
            "label2id": ckpt["label2id"],
            "id2label": ckpt["id2label"],
            "num_classes": ckpt["num_classes"],
            "norm_mode": best_norm,
            "temperature": opt_temp,
            "confidence_threshold": 0.45,
            "entropy_threshold": 0.72,
            "source_experiment": best_name,
        },
        prod_dir / "agroguard_best.pth",
    )

    # 2. Corruption Robustness
    base_corruptions = _eval_corrupted_test(base_model, manifest["splits"]["test"], "imagenet", device, temperature=1.0)
    agro_corruptions = _eval_corrupted_test(agro_model, manifest["splits"]["test"], best_norm, device, temperature=opt_temp)
    _plot_corruption_curves(base_corruptions, agro_corruptions, Path("results/figures/corruption_robustness.png"))

    # 3. Grad-CAM Explainability Study
    pv_hf = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset")
    xai_summary = _run_gradcam_study(
        base_model=base_model,
        agro_model=agro_model,
        agro_norm=best_norm,
        test_entries=manifest["splits"]["test"],
        pv_hf_test=pv_hf["test"],
        device=device,
    )

    out = {
        "best_model_name": best_name,
        "best_norm_mode": best_norm,
        "optimal_temperature": round(opt_temp, 4),
        "calibration": {
            "baseline_uncalibrated": {k: v for k, v in base_cal.items() if k != "bins"},
            "agroguard_uncalibrated": {k: v for k, v in uncal_test.items() if k != "bins"},
            "agroguard_temp_scaled": {k: v for k, v in cal_test.items() if k != "bins"},
        },
        "risk_coverage_curve": risk_cov,
        "corruption_robustness": {
            "baseline": base_corruptions,
            "agroguard": agro_corruptions,
        },
        "gradcam_saliency_diagnostics": xai_summary,
    }
    with Path("results/reliability_and_xai.json").open("w") as f:
        json.dump(out, f, indent=2)

    print("\n=== Calibration Summary ===")
    print("Baseline uncal :", out["calibration"]["baseline_uncalibrated"])
    print("AgroGuard uncal:", out["calibration"]["agroguard_uncalibrated"])
    print("AgroGuard cal  :", out["calibration"]["agroguard_temp_scaled"])
    print("Grad-CAM diagnostics:", json.dumps(xai_summary, indent=2))


if __name__ == "__main__":
    main()
