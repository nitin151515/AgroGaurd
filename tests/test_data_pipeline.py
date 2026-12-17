"""Unit tests for taxonomy mappings, perceptual-hash leakage detection, and transforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from agroguard.data.leakage import (
    SampleRecord,
    audit_leakage,
    compute_dhash,
    hamming_distance,
    stratified_group_split,
)
from agroguard.data.taxonomy import (
    HF_PLANTVILLAGE_CLASSES,
    PLANTDOC_CLASSES,
    PLANTDOC_ORDER_IN_PLANTVILLAGE,
    PLANTDOC_TO_PLANTVILLAGE_IDX,
    PLANTVILLAGE_IDX_TO_PLANTDOC_IDX,
)
from agroguard.data.transforms import (
    apply_corruption,
    build_eval_transforms,
    build_train_transforms,
)


def test_taxonomy_bijection_integrity():
    assert len(PLANTDOC_CLASSES) == 28
    assert len(HF_PLANTVILLAGE_CLASSES) == 38
    assert len(PLANTDOC_TO_PLANTVILLAGE_IDX) == 28
    assert len(PLANTVILLAGE_IDX_TO_PLANTDOC_IDX) == 28
    assert len(set(PLANTDOC_ORDER_IN_PLANTVILLAGE)) == 28
    for idx in PLANTDOC_ORDER_IN_PLANTVILLAGE:
        assert 0 <= idx < 38


def test_dhash_similarity_and_leakage_audit():
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    img1 = Image.fromarray(arr)
    # Slight brightness change should yield identical or near-identical dHash
    img2 = Image.fromarray(np.clip(arr.astype(np.int16) + 8, 0, 255).astype(np.uint8))
    h1 = compute_dhash(img1)
    h2 = compute_dhash(img2)
    assert hamming_distance(h1, h2) <= 4

    records = [
        SampleRecord(path="/a.jpg", label_id=0, label_name="c0", split="train", sha256="aaa", dhash=h1),
        SampleRecord(path="/b.jpg", label_id=0, label_name="c0", split="val", sha256="aaa", dhash=h1),
        SampleRecord(path="/c.jpg", label_id=1, label_name="c1", split="test", sha256="ccc", dhash=h2 ^ 0xFFFFFFFFFFFFFFFF),
    ]
    report = audit_leakage(records, near_hamming_threshold=4)
    assert len(report.exact_cross_split_matches) == 1


def test_stratified_group_split_keeps_duplicates_together():
    records = []
    # Class 0: 4 distinct clusters (2 images in cluster 0)
    records.append(SampleRecord(path="/0a.jpg", label_id=0, label_name="c0", split="train", sha256="s0", dhash=0b1111000011110000))
    records.append(SampleRecord(path="/0b.jpg", label_id=0, label_name="c0", split="train", sha256="s0", dhash=0b1111000011110000))
    records.append(SampleRecord(path="/0c.jpg", label_id=0, label_name="c0", split="train", sha256="s1", dhash=0b0000111100001111))
    records.append(SampleRecord(path="/0d.jpg", label_id=0, label_name="c0", split="train", sha256="s2", dhash=0b1010101010101010))
    records.append(SampleRecord(path="/0e.jpg", label_id=0, label_name="c0", split="train", sha256="s3", dhash=0b0101010101010101))
    # Class 1: 1 cluster (must stay in train)
    records.append(SampleRecord(path="/1a.jpg", label_id=1, label_name="c1", split="train", sha256="s4", dhash=0b1100110011001100))

    tr, va = stratified_group_split(records, val_ratio=0.25, seed=42, hamming_threshold=2)
    tr_shas = {r.sha256 for r in tr}
    va_shas = {r.sha256 for r in va}
    assert tr_shas.isdisjoint(va_shas)
    assert any(r.label_id == 1 for r in tr)


def test_transforms_and_corruptions():
    img = Image.new("RGB", (300, 260), color=(60, 140, 50))
    for norm in ("imagenet", "hf_mobilenet_v2"):
        for aug in ("baseline", "field_robust"):
            t = build_train_transforms(aug_mode=aug, norm_mode=norm)
            out = t(img)
            assert isinstance(out, torch.Tensor)
            assert out.shape == (3, 224, 224)
        ev = build_eval_transforms(norm_mode=norm)
        assert ev(img).shape == (3, 224, 224)

    for corr in ("clean", "gaussian_blur", "brightness_dark", "brightness_bright", "gaussian_noise"):
        degraded = apply_corruption(img, corr, severity=2, seed=42)
        assert degraded.size == (300, 260)
        assert degraded.mode == "RGB"
