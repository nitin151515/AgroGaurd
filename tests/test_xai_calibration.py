"""Unit tests for Grad-CAM, temperature scaling, uncertainty, and abstention."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import MobileNetV2Config, MobileNetV2ForImageClassification

from agroguard.calibration.temperature import (
    TemperatureScaler,
    compute_calibration_metrics,
    compute_uncertainty_metrics,
    decide_abstention,
    evaluate_risk_coverage,
)
from agroguard.models.mobilenetv2 import build_classifier_head
from agroguard.xai.gradcam import GradCAM, compute_saliency_diagnostics, overlay_heatmap


def _make_tiny_mobilenet(num_classes: int = 28) -> MobileNetV2ForImageClassification:
    cfg = MobileNetV2Config(num_labels=num_classes)
    model = MobileNetV2ForImageClassification(cfg)
    in_features = model.classifier.in_features
    model.classifier = build_classifier_head(in_features, num_classes)
    model.eval()
    return model


def test_gradcam_shape_and_diagnostics():
    model = _make_tiny_mobilenet(num_classes=6)
    cam = GradCAM(model)
    try:
        x = torch.randn(1, 3, 224, 224)
        heatmap, pred_cls, logits = cam.generate(x)
        assert heatmap.shape == (224, 224)
        assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0
        assert logits.shape == (1, 6)
        assert 0 <= pred_cls < 6

        diag = compute_saliency_diagnostics(model, x, heatmap, pred_cls, steps=3)
        assert "center_to_border_ratio" in diag
        assert "deletion_auc_0_50" in diag

        base_img = Image.new("RGB", (224, 224), color=(100, 150, 80))
        overlay = overlay_heatmap(base_img, heatmap)
        assert overlay.size == (224, 224)
        assert overlay.mode == "RGB"
    finally:
        cam.close()


def test_temperature_scaling_reduces_overconfident_nll():
    rng = np.random.default_rng(7)
    n, c = 300, 6
    labels = rng.integers(0, c, size=n)
    # Construct severely overconfident logits (multiplied by 6.0)
    logits = rng.normal(0.0, 1.0, size=(n, c)).astype(np.float32)
    for i in range(n):
        logits[i, labels[i]] += 2.2
    logits *= 5.0

    uncal = compute_calibration_metrics(logits, labels, temperature=1.0)
    scaler = TemperatureScaler()
    t_opt = scaler.fit(logits, labels)
    cal = compute_calibration_metrics(logits, labels, temperature=t_opt)

    assert t_opt > 1.2
    assert cal["nll"] < uncal["nll"]
    assert cal["ece"] < uncal["ece"]


def test_uncertainty_and_abstention():
    # Sharp confident distribution vs uniform distribution
    sharp = np.array([0.92, 0.03, 0.02, 0.01, 0.01, 0.01], dtype=np.float32)
    uniform = np.full(6, 1.0 / 6.0, dtype=np.float32)

    d_sharp = decide_abstention(sharp, confidence_threshold=0.5, entropy_threshold=0.7)
    d_unif = decide_abstention(uniform, confidence_threshold=0.5, entropy_threshold=0.7)
    assert not d_sharp.abstained
    assert d_unif.abstained
    assert d_unif.reason is not None

    unc = compute_uncertainty_metrics(np.stack([sharp, uniform]))
    assert unc["normalized_entropy"][0] < unc["normalized_entropy"][1]

    rc = evaluate_risk_coverage(
        np.stack([sharp, uniform]),
        np.array([0, 1]),
        thresholds=(0.0, 0.5),
    )
    assert len(rc) == 2
    assert rc[1]["coverage"] == 0.5
