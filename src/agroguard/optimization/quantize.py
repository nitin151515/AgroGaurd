"""PyTorch dynamic quantization, ONNX FP32/INT8 export, and CPU latency benchmarking."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)


class _ModelLogitsWrapper(nn.Module):
    """Wrap HuggingFace MobileNetV2ForImageClassification so ONNX returns a plain tensor."""

    def __init__(self, hf_model: nn.Module) -> None:
        super().__init__()
        self.model = hf_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values).logits


class _NumpyCalibrationReader(CalibrationDataReader):
    """Feeds validation batches to ONNX Runtime static INT8 quantizer."""

    def __init__(self, input_name: str, samples: List[np.ndarray]) -> None:
        self.input_name = input_name
        self._iter = iter([{input_name: s} for s in samples])

    def get_next(self):
        return next(self._iter, None)


def apply_pytorch_dynamic_quantization(model: nn.Module) -> nn.Module:
    """Apply PyTorch dynamic INT8 quantization to Linear layers (classifier head)."""
    cpu_model = copy.deepcopy(model).cpu().eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        cpu_model, {nn.Linear}, dtype=torch.qint8
    )
    return quantized


def export_onnx_fp32(
    model: nn.Module,
    output_path: Path,
    image_size: int = 224,
) -> Path:
    """Export MobileNetV2 model to FP32 ONNX graph."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_wrapper = _ModelLogitsWrapper(copy.deepcopy(model).cpu().eval())
    dummy = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    torch.onnx.export(
        cpu_wrapper,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )
    return output_path


def quantize_onnx_dynamic_int8(fp32_onnx_path: Path, int8_onnx_path: Path) -> Path:
    """Quantize Conv/MatMul weights of ONNX model to INT8/QUInt8 dynamically."""
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QUInt8,
    )
    return int8_onnx_path


def quantize_onnx_static_int8(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    calibration_samples: List[np.ndarray],
) -> Path:
    """Apply static QDQ INT8 quantization (activations + Conv/MatMul weights) on CPU."""
    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    reader = _NumpyCalibrationReader("pixel_values", calibration_samples)
    quantize_static(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    return int8_onnx_path


def benchmark_pytorch_cpu(
    model: nn.Module,
    sample_batch: torch.Tensor,
    num_warmup: int = 10,
    num_runs: int = 80,
    num_threads: Optional[int] = None,
) -> Dict[str, float]:
    """Measure CPU inference latency (mean, p50, p95 ms) for PyTorch model."""
    prev_threads = torch.get_num_threads()
    if num_threads is not None:
        torch.set_num_threads(num_threads)

    cpu_model = model.cpu().eval()
    x = sample_batch.cpu()
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = cpu_model(x)
        latencies_ms: List[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _ = cpu_model(x)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    if num_threads is not None:
        torch.set_num_threads(prev_threads)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_img_per_sec": round(float(1000.0 * x.shape[0] / arr.mean()), 2),
    }


def make_ort_session(onnx_path: Path, intra_op_threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def benchmark_onnx_cpu(
    onnx_path: Path,
    sample_np: np.ndarray,
    num_warmup: int = 10,
    num_runs: int = 80,
    intra_op_threads: int = 4,
) -> Dict[str, float]:
    """Measure CPU inference latency (mean, p50, p95 ms) for ONNX Runtime."""
    sess = make_ort_session(onnx_path, intra_op_threads=intra_op_threads)
    feed = {"pixel_values": sample_np.astype(np.float32)}
    for _ in range(num_warmup):
        _ = sess.run(["logits"], feed)

    latencies_ms: List[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], feed)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_img_per_sec": round(float(1000.0 * sample_np.shape[0] / arr.mean()), 2),
    }


def collect_onnx_logits(
    onnx_path: Path,
    loader,
    intra_op_threads: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate ONNX model over a PyTorch DataLoader."""
    sess = make_ort_session(onnx_path, intra_op_threads=intra_op_threads)
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in loader:
        pv = batch["pixel_values"].numpy().astype(np.float32)
        logits = sess.run(["logits"], {"pixel_values": pv})[0]
        all_logits.append(logits)
        all_labels.append(batch["labels"].numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)
