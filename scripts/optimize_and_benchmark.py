"""Export FP32/INT8 quantized models and benchmark CPU size, latency, and predictive accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agroguard.data.datasets import ManifestImageDataset, load_split_manifest
from agroguard.data.taxonomy import PLANTDOC_CLASSES
from agroguard.data.transforms import build_eval_transforms
from agroguard.evaluation.metrics import (
    collect_logits_and_labels,
    compute_classification_metrics,
)
from agroguard.models.mobilenetv2 import build_plantdoc_model, load_baseline_checkpoint
from agroguard.optimization.quantize import (
    apply_pytorch_dynamic_quantization,
    benchmark_onnx_cpu,
    benchmark_pytorch_cpu,
    collect_onnx_logits,
    export_onnx_fp32,
    quantize_onnx_dynamic_int8,
    quantize_onnx_static_int8,
)
from agroguard.utils.reproducibility import seed_everything


def _file_size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 3)


def main() -> None:
    seed_everything(42)
    manifest = load_split_manifest(Path("results/plantdoc_splits.json"))

    prod_ckpt_path = Path("checkpoints/agroguard_production/agroguard_best.pth")
    ckpt = torch.load(prod_ckpt_path, map_location="cpu", weights_only=False)
    norm_mode = ckpt["norm_mode"]

    agro_fp32 = build_plantdoc_model(num_classes=len(PLANTDOC_CLASSES), dropout_p=0.1)
    agro_fp32.load_state_dict(ckpt["model_state_dict"])
    agro_fp32.cpu().eval()

    val_ds = ManifestImageDataset(manifest["splits"]["val"], transform=build_eval_transforms(norm_mode=norm_mode))
    test_ds = ManifestImageDataset(manifest["splits"]["test"], transform=build_eval_transforms(norm_mode=norm_mode))
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    sample_tensor = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    sample_np = sample_tensor.numpy()

    opt_dir = Path("checkpoints/agroguard_production")
    fp32_onnx = export_onnx_fp32(agro_fp32, opt_dir / "agroguard_fp32.onnx")
    dyn_onnx = quantize_onnx_dynamic_int8(fp32_onnx, opt_dir / "agroguard_dyn_int8.onnx")

    # Calibration subset (100 validation images) for Static QDQ INT8 quantization
    cal_samples = [val_ds[i]["pixel_values"].unsqueeze(0).numpy().astype(np.float32) for i in range(min(100, len(val_ds)))]
    stat_onnx = quantize_onnx_static_int8(fp32_onnx, opt_dir / "agroguard_static_int8.onnx", cal_samples)

    # PyTorch Dynamic INT8 quantization (Linear layers)
    torch_dyn = apply_pytorch_dynamic_quantization(agro_fp32)
    torch_dyn_path = opt_dir / "agroguard_pytorch_dyn_int8.pth"
    torch.save(torch_dyn.state_dict(), torch_dyn_path)

    # Original baseline checkpoint FP32 benchmark for size/latency reference
    orig_fp32, _ = load_baseline_checkpoint(Path("plantdoc_mobilenetv2.pth"), device=torch.device("cpu"))

    variants = []

    # 1. Original baseline FP32 PyTorch
    orig_test_ds = ManifestImageDataset(manifest["splits"]["test"], transform=build_eval_transforms(norm_mode="imagenet"))
    orig_test_loader = DataLoader(orig_test_ds, batch_size=32, shuffle=False, num_workers=0)
    l_orig, y_orig = collect_logits_and_labels(orig_fp32, orig_test_loader, torch.device("cpu"))
    m_orig = compute_classification_metrics(l_orig, y_orig, PLANTDOC_CLASSES)
    lat_orig_4t = benchmark_pytorch_cpu(orig_fp32, sample_tensor, num_threads=4)
    lat_orig_1t = benchmark_pytorch_cpu(orig_fp32, sample_tensor, num_threads=1)
    variants.append({
        "variant": "Baseline PyTorch FP32 (original)",
        "size_mb": _file_size_mb(Path("plantdoc_mobilenetv2.pth")),
        "accuracy": round(m_orig["accuracy"], 4),
        "macro_f1": round(m_orig["macro_f1"], 4),
        "weighted_f1": round(m_orig["weighted_f1"], 4),
        "cpu_4threads": lat_orig_4t,
        "cpu_1thread": lat_orig_1t,
    })

    # 2. AgroGuard FP32 PyTorch
    l_fp32, y_fp32 = collect_logits_and_labels(agro_fp32, test_loader, torch.device("cpu"))
    m_fp32 = compute_classification_metrics(l_fp32, y_fp32, PLANTDOC_CLASSES)
    variants.append({
        "variant": "AgroGuard PyTorch FP32",
        "size_mb": _file_size_mb(prod_ckpt_path),
        "accuracy": round(m_fp32["accuracy"], 4),
        "macro_f1": round(m_fp32["macro_f1"], 4),
        "weighted_f1": round(m_fp32["weighted_f1"], 4),
        "cpu_4threads": benchmark_pytorch_cpu(agro_fp32, sample_tensor, num_threads=4),
        "cpu_1thread": benchmark_pytorch_cpu(agro_fp32, sample_tensor, num_threads=1),
    })

    # 3. AgroGuard PyTorch Dynamic INT8 (Linear layers)
    l_tdyn, y_tdyn = collect_logits_and_labels(torch_dyn, test_loader, torch.device("cpu"))
    m_tdyn = compute_classification_metrics(l_tdyn, y_tdyn, PLANTDOC_CLASSES)
    variants.append({
        "variant": "AgroGuard PyTorch Dynamic INT8",
        "size_mb": _file_size_mb(torch_dyn_path),
        "accuracy": round(m_tdyn["accuracy"], 4),
        "macro_f1": round(m_tdyn["macro_f1"], 4),
        "weighted_f1": round(m_tdyn["weighted_f1"], 4),
        "cpu_4threads": benchmark_pytorch_cpu(torch_dyn, sample_tensor, num_threads=4),
        "cpu_1thread": benchmark_pytorch_cpu(torch_dyn, sample_tensor, num_threads=1),
    })

    # 4. ONNX FP32, Dynamic INT8, Static QDQ INT8
    for label, path in [
        ("AgroGuard ONNX FP32", fp32_onnx),
        ("AgroGuard ONNX Dynamic INT8", dyn_onnx),
        ("AgroGuard ONNX Static QDQ INT8", stat_onnx),
    ]:
        lo, yo = collect_onnx_logits(path, test_loader, intra_op_threads=4)
        mo = compute_classification_metrics(lo, yo, PLANTDOC_CLASSES)
        variants.append({
            "variant": label,
            "size_mb": _file_size_mb(path),
            "accuracy": round(mo["accuracy"], 4),
            "macro_f1": round(mo["macro_f1"], 4),
            "weighted_f1": round(mo["weighted_f1"], 4),
            "cpu_4threads": benchmark_onnx_cpu(path, sample_np, intra_op_threads=4),
            "cpu_1thread": benchmark_onnx_cpu(path, sample_np, intra_op_threads=1),
        })

    out_path = Path("results/optimization_benchmark.json")
    with out_path.open("w") as f:
        json.dump({"variants": variants}, f, indent=2)

    print("\n=== CPU Optimization Benchmark ===")
    for v in variants:
        print(
            f"{v['variant']:34s} | size={v['size_mb']:6.2f} MB | acc={v['accuracy']:.4f} | "
            f"mF1={v['macro_f1']:.4f} | 4T p50={v['cpu_4threads']['p50_ms']:6.2f}ms | "
            f"1T p50={v['cpu_1thread']['p50_ms']:6.2f}ms"
        )


if __name__ == "__main__":
    main()
