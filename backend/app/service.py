"""Inference, validation, temperature-scaled uncertainty, and Grad-CAM service."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError

from agroguard.calibration.temperature import decide_abstention
from agroguard.data.taxonomy import PLANTDOC_CLASSES
from agroguard.data.transforms import build_eval_transforms
from agroguard.models.mobilenetv2 import build_plantdoc_architecture
from agroguard.utils.reproducibility import resolve_device
from agroguard.xai.gradcam import GradCAM, encode_pil_to_base64_png, overlay_heatmap

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIM = 32
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(Exception):
    """Raised when an uploaded image fails validation checks."""

    def __init__(self, message: str, status_code: int = 400, code: str = "INVALID_IMAGE") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def parse_plantdoc_label(label: str) -> Tuple[str, str, bool]:
    """Split a PlantDoc class label into (crop, condition, is_healthy)."""
    lower = label.lower()
    # Map known healthy class names (in PlantDoc, healthy leaves have no disease suffix)
    healthy_labels = {
        "apple leaf",
        "bell_pepper leaf",
        "blueberry leaf",
        "cherry leaf",
        "peach leaf",
        "raspberry leaf",
        "soyabean leaf",
        "strawberry leaf",
        "tomato leaf",
        "grape leaf",
    }
    is_healthy = lower in healthy_labels
    tokens = label.replace("_", " ").split()
    crop = tokens[0].capitalize() if tokens else "Unknown"
    if crop == "Bell":
        crop = "Bell Pepper"
        rest = " ".join(tokens[2:]) if len(tokens) > 2 else "leaf"
    else:
        rest = " ".join(tokens[1:]) if len(tokens) > 1 else label
    condition = "Healthy Leaf" if is_healthy else rest.replace("leaf", "").strip().title() or rest.title()
    return crop, condition, is_healthy


def validate_and_decode_image(raw_bytes: bytes, filename: str = "upload") -> Image.Image:
    """Validate uploaded bytes and decode safely to RGB PIL image."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded file is empty.", status_code=400, code="EMPTY_FILE")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ImageValidationError(
            f"File size exceeds maximum allowed {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            status_code=413,
            code="FILE_TOO_LARGE",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{fmt or 'unknown'}'. Allowed: JPEG, PNG, WEBP.",
                    status_code=415,
                    code="UNSUPPORTED_FORMAT",
                )
            probe.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                raise ImageValidationError(
                    f"Image dimensions ({w}x{h}) are too small; minimum is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}.",
                    status_code=400,
                    code="IMAGE_TOO_SMALL",
                )
            if w * h > MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    f"Image resolution ({w}x{h}) exceeds {MAX_IMAGE_PIXELS:,} pixel safety limit.",
                    status_code=400,
                    code="IMAGE_TOO_LARGE",
                )
            return img.convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Could not decode '{filename}' as a valid image: {exc}",
            status_code=400,
            code="CORRUPT_IMAGE",
        ) from exc


class AgroGuardService:
    """Thread-safe inference wrapper holding calibrated MobileNetV2 and Grad-CAM."""

    def __init__(self, checkpoint_path: Optional[Path] = None, device: Optional[str] = None) -> None:
        self.device = resolve_device(device or os.getenv("AGROGUARD_DEVICE", "cpu"))
        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)
        self.model = None
        self.gradcam: Optional[GradCAM] = None
        self.classes: List[str] = list(PLANTDOC_CLASSES)
        self.norm_mode: str = "hf_mobilenet_v2"
        self.temperature: float = 1.0
        self.confidence_threshold: float = 0.45
        self.entropy_threshold: float = 0.72
        self.source_experiment: str = "unknown"
        self.transform = None
        self._load()

    @staticmethod
    def _resolve_checkpoint_path(explicit: Optional[Path]) -> Path:
        if explicit is not None:
            return explicit
        env_path = os.getenv("AGROGUARD_CHECKPOINT")
        if env_path:
            return Path(env_path)
        prod = Path("checkpoints/agroguard_production/agroguard_best.pth")
        if prod.exists():
            return prod
        return Path("plantdoc_mobilenetv2.pth")

    def _load(self) -> None:
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        num_classes = int(ckpt.get("num_classes", len(PLANTDOC_CLASSES)))
        id2label = ckpt.get("id2label")
        if id2label:
            self.classes = [id2label[i] if i in id2label else id2label[str(i)] for i in range(num_classes)]

        self.norm_mode = ckpt.get("norm_mode", "imagenet")
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.confidence_threshold = float(ckpt.get("confidence_threshold", 0.45))
        self.entropy_threshold = float(ckpt.get("entropy_threshold", 0.72))
        self.source_experiment = str(
            ckpt.get("source_experiment", self.checkpoint_path.stem)
        )

        model = build_plantdoc_architecture(num_classes=num_classes, dropout_p=0.1)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device).eval()

        self.model = model
        self.gradcam = GradCAM(model)
        self.transform = build_eval_transforms(norm_mode=self.norm_mode)

    def predict(
        self,
        image: Image.Image,
        filename: str = "upload.jpg",
        confidence_threshold: Optional[float] = None,
        entropy_threshold: Optional[float] = None,
        include_gradcam: bool = True,
    ) -> Dict:
        if self.model is None or self.transform is None:
            raise RuntimeError("AgroGuard model is not loaded.")

        conf_thr = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        ent_thr = (
            self.entropy_threshold
            if entropy_threshold is None
            else float(entropy_threshold)
        )

        t0 = time.perf_counter()
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        t_inf0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(tensor).logits
        t_inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        scaled_logits = logits[0] / self.temperature
        probs = F.softmax(scaled_logits, dim=0).cpu().numpy()

        decision = decide_abstention(
            probs, confidence_threshold=conf_thr, entropy_threshold=ent_thr
        )

        sorted_idxs = np.argsort(probs)[::-1][:3]
        top_3 = []
        for rank, cls_idx in enumerate(sorted_idxs, start=1):
            label = self.classes[int(cls_idx)]
            crop, condition, is_healthy = parse_plantdoc_label(label)
            p = float(probs[int(cls_idx)])
            top_3.append(
                {
                    "rank": rank,
                    "class_id": int(cls_idx),
                    "label": label,
                    "crop": crop,
                    "condition": condition,
                    "is_healthy": is_healthy,
                    "probability": round(p, 4),
                    "confidence_pct": round(p * 100.0, 2),
                }
            )

        t_cam_ms = 0.0
        gradcam_payload = {
            "enabled": include_gradcam,
            "overlay_data_url": None,
            "heatmap_data_url": None,
            "center_to_border_ratio": None,
        }
        if include_gradcam and self.gradcam is not None:
            t_cam0 = time.perf_counter()
            heatmap, target_idx, _ = self.gradcam.generate(
                tensor, target_class=decision.predicted_idx
            )
            display_img = image.resize((224, 224), Image.Resampling.BILINEAR)
            overlay_img = overlay_heatmap(display_img, heatmap, alpha=0.45, colormap_name="jet")

            # Standalone heatmap PNG for optional side-by-side inspection
            import matplotlib
            cmap = matplotlib.colormaps["jet"]
            hm_rgb = Image.fromarray((cmap(heatmap)[:, :, :3] * 255.0).astype(np.uint8))

            h, w = heatmap.shape
            mh, mw = int(0.2 * h), int(0.2 * w)
            cmask = np.zeros_like(heatmap, dtype=bool)
            cmask[mh : h - mh, mw : w - mw] = True
            c_ratio = float(heatmap[cmask].mean()) / max(1e-6, float(heatmap[~cmask].mean()))

            gradcam_payload = {
                "enabled": True,
                "overlay_data_url": f"data:image/png;base64,{encode_pil_to_base64_png(overlay_img)}",
                "heatmap_data_url": f"data:image/png;base64,{encode_pil_to_base64_png(hm_rgb)}",
                "center_to_border_ratio": round(c_ratio, 3),
            }
            t_cam_ms = (time.perf_counter() - t_cam0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0

        if decision.abstained:
            guidance = (
                "Prediction withheld due to high uncertainty. Retake a close-up, well-lit photo "
                "focused on the affected leaf surface against a plain background, or consult an agronomist."
            )
        else:
            guidance = (
                "Prediction meets calibrated confidence criteria. Inspect the Grad-CAM overlay "
                "to confirm attention aligns with leaf lesions rather than background clutter."
            )

        return {
            "filename": filename,
            "image_width": image.size[0],
            "image_height": image.size[1],
            "prediction": None if decision.abstained else top_3[0],
            "top_3": top_3,
            "uncertainty": {
                "calibrated_confidence": round(decision.confidence, 4),
                "normalized_entropy": round(decision.normalized_entropy, 4),
                "top2_margin": round(decision.margin, 4),
                "temperature": round(self.temperature, 4),
                "confidence_threshold": round(conf_thr, 4),
                "entropy_threshold": round(ent_thr, 4),
                "abstained": decision.abstained,
                "status": "uncertain" if decision.abstained else "confident",
                "reason": decision.reason,
                "guidance": guidance,
            },
            "gradcam": gradcam_payload,
            "latency_ms": {
                "inference_ms": round(t_inf_ms, 2),
                "gradcam_ms": round(t_cam_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }
