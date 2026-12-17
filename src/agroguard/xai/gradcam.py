"""Grad-CAM visualization and saliency faithfulness metrics for MobileNetV2."""

from __future__ import annotations

import base64
import io
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping for MobileNetV2ForImageClassification."""

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
    ) -> None:
        self.model = model
        self.target_layer = (
            target_layer
            if target_layer is not None
            else self._default_target_layer(model)
        )
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = [
            self.target_layer.register_forward_hook(self._forward_hook),
            self.target_layer.register_full_backward_hook(self._backward_hook),
        ]

    @staticmethod
    def _default_target_layer(model: nn.Module) -> nn.Module:
        if hasattr(model, "mobilenet_v2"):
            if hasattr(model.mobilenet_v2, "conv_1x1"):
                return model.mobilenet_v2.conv_1x1
            return model.mobilenet_v2.layer[-1]
        raise ValueError("Could not infer default target layer for Grad-CAM.")

    def _forward_hook(self, _module, _inputs, output) -> None:
        self._activations = output.detach()

    def _backward_hook(self, _module, _grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, torch.Tensor]:
        """Compute normalized 2D Grad-CAM heatmap in [0, 1] for a single image tensor (1, C, H, W)."""
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError("GradCAM.generate expects input tensor of shape (1, C, H, W).")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = input_tensor.clone().detach().requires_grad_(True)
        out = self.model(x)
        logits = out.logits if hasattr(out, "logits") else out

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        score = logits[0, target_class]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        # Global-average-pool gradients across spatial dimensions -> channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        if was_training:
            self.model.train()
        return cam_np.astype(np.float32), target_class, logits.detach()


def overlay_heatmap(
    base_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap onto an RGB PIL image."""
    rgb = base_image.convert("RGB")
    h_resized = Image.fromarray((np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)).resize(
        rgb.size, Image.Resampling.BILINEAR
    )
    norm_map = np.asarray(h_resized, dtype=np.float32) / 255.0
    cmap = matplotlib.colormaps[colormap_name]
    colored = (cmap(norm_map)[:, :, :3] * 255.0).astype(np.uint8)
    base_arr = np.asarray(rgb, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base_arr + alpha * colored.astype(np.float32), 0, 255).astype(
        np.uint8
    )
    return Image.fromarray(blended)


def encode_pil_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL image to a base64 PNG data string (without data URI prefix)."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def compute_saliency_diagnostics(
    model: nn.Module,
    input_tensor: torch.Tensor,
    heatmap: np.ndarray,
    target_class: int,
    steps: int = 5,
) -> Dict[str, float]:
    """Compute center-vs-border attention ratio and deletion faithfulness drop."""
    h, w = heatmap.shape
    margin_h, margin_w = max(1, int(0.2 * h)), max(1, int(0.2 * w))
    center_mask = np.zeros_like(heatmap, dtype=bool)
    center_mask[margin_h : h - margin_h, margin_w : w - margin_w] = True
    center_mean = float(heatmap[center_mask].mean())
    border_mean = float(heatmap[~center_mask].mean())
    center_to_border = center_mean / max(1e-6, border_mean)

    # Deletion faithfulness: mask top-k% most salient pixels and measure target probability drop
    model.eval()
    with torch.no_grad():
        base_logits = model(input_tensor).logits
        base_prob = float(F.softmax(base_logits, dim=1)[0, target_class].item())

        flat_order = np.argsort(heatmap.flatten())[::-1]
        fractions = np.linspace(0.0, 0.5, steps + 1)[1:]  # 10%..50% deletion
        probs = [base_prob]
        baseline_val = input_tensor.mean(dim=(2, 3), keepdim=True)

        for frac in fractions:
            k = int(frac * flat_order.size)
            mask = np.ones(flat_order.size, dtype=np.float32)
            mask[flat_order[:k]] = 0.0
            mask_t = torch.from_numpy(mask.reshape(1, 1, h, w)).to(input_tensor.device)
            masked = input_tensor * mask_t + baseline_val * (1.0 - mask_t)
            p = float(F.softmax(model(masked).logits, dim=1)[0, target_class].item())
            probs.append(p)

    # Normalized deletion AUC (lower = sharper faithfulness to important regions)
    x_axis = np.linspace(0.0, 0.5, steps + 1)
    deletion_auc = float(np.trapezoid(probs, x_axis) / 0.5)
    drop_at_20pct = float(base_prob - probs[min(2, len(probs) - 1)])

    return {
        "center_attention_mean": center_mean,
        "border_attention_mean": border_mean,
        "center_to_border_ratio": center_to_border,
        "base_target_prob": base_prob,
        "deletion_auc_0_50": deletion_auc,
        "prob_drop_at_20pct_deletion": drop_at_20pct,
    }
