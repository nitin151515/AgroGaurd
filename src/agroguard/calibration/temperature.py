"""Post-hoc Temperature Scaling, ECE/Brier metrics, reliability diagrams, and abstention."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """Single-parameter temperature scaling fitted on validation logits."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(
            torch.ones(1, dtype=torch.float32) * float(initial_temperature)
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.clamp(self.temperature, min=0.05, max=20.0)
        return logits / temp

    @torch.no_grad()
    def get_temperature(self) -> float:
        return float(torch.clamp(self.temperature, min=0.05, max=20.0).item())

    def fit(
        self,
        val_logits: np.ndarray,
        val_labels: np.ndarray,
        max_iter: int = 100,
    ) -> float:
        """Optimize scalar temperature to minimize validation cross-entropy (NLL)."""
        logits_t = torch.from_numpy(val_logits).float()
        labels_t = torch.from_numpy(val_labels).long()
        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.LBFGS([self.temperature], lr=0.05, max_iter=max_iter)

        def _closure():
            optimizer.zero_grad()
            loss = criterion(self.forward(logits_t), labels_t)
            loss.backward()
            return loss

        optimizer.step(_closure)
        return self.get_temperature()


def compute_calibration_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> Dict:
    """Compute NLL, Brier score, Expected Calibration Error (ECE), MCE, and bin stats."""
    scaled = torch.from_numpy(logits).float() / float(temperature)
    probs = F.softmax(scaled, dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    accuracies = (preds == labels).astype(np.float32)

    nll = float(F.cross_entropy(scaled, torch.from_numpy(labels).long()).item())

    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes, dtype=np.float32)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_info: List[Dict] = []
    n = len(labels)

    for b_idx in range(n_bins):
        lo, hi = bin_boundaries[b_idx], bin_boundaries[b_idx + 1]
        if b_idx == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            gap = abs(bin_acc - bin_conf)
            ece += (count / n) * gap
            mce = max(mce, gap)
        else:
            bin_acc = 0.0
            bin_conf = 0.0
        bins_info.append(
            {
                "bin_low": round(float(lo), 4),
                "bin_high": round(float(hi), 4),
                "count": count,
                "accuracy": round(bin_acc, 4),
                "confidence": round(bin_conf, 4),
            }
        )

    return {
        "temperature": round(float(temperature), 4),
        "accuracy": round(float(np.mean(accuracies)), 4),
        "nll": round(nll, 4),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
        "mce": round(float(mce), 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "bins": bins_info,
    }


def compute_uncertainty_metrics(probs: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute predictive confidence, normalized Shannon entropy, and top-2 margin."""
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0)
    num_classes = probs.shape[1]
    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    norm_entropy = entropy / np.log(num_classes)
    sorted_probs = np.sort(probs, axis=1)
    max_prob = sorted_probs[:, -1]
    margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    return {
        "max_prob": max_prob,
        "entropy": entropy,
        "normalized_entropy": norm_entropy,
        "margin": margin,
    }


@dataclass
class AbstentionDecision:
    """Decision record for uncertainty-aware prediction."""

    predicted_idx: int
    confidence: float
    normalized_entropy: float
    margin: float
    abstained: bool
    reason: Optional[str]


def decide_abstention(
    probs_1d: np.ndarray,
    confidence_threshold: float = 0.45,
    entropy_threshold: float = 0.72,
) -> AbstentionDecision:
    """Decide whether to emit a diagnosis or abstain due to high uncertainty."""
    eps = 1e-12
    clipped = np.clip(probs_1d, eps, 1.0)
    num_classes = len(probs_1d)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    norm_entropy = float(entropy / np.log(num_classes))
    order = np.argsort(probs_1d)[::-1]
    top1_idx = int(order[0])
    conf = float(probs_1d[top1_idx])
    margin = float(probs_1d[order[0]] - probs_1d[order[1]])

    reasons: List[str] = []
    if conf < confidence_threshold:
        reasons.append(f"calibrated confidence {conf:.2%} < {confidence_threshold:.0%} threshold")
    if norm_entropy > entropy_threshold:
        reasons.append(f"normalized entropy {norm_entropy:.2f} > {entropy_threshold:.2f} threshold")

    return AbstentionDecision(
        predicted_idx=top1_idx,
        confidence=conf,
        normalized_entropy=norm_entropy,
        margin=margin,
        abstained=len(reasons) > 0,
        reason="; ".join(reasons) if reasons else None,
    )


def evaluate_risk_coverage(
    probs: np.ndarray,
    labels: np.ndarray,
    thresholds: Sequence[float] = (0.0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8),
) -> List[Dict]:
    """Compute selective accuracy, coverage, and abstention rate across confidence thresholds."""
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    correct = (preds == labels).astype(np.float32)

    rows: List[Dict] = []
    n = len(labels)
    for thr in thresholds:
        accepted = confs >= thr
        cov = float(np.sum(accepted) / n)
        sel_acc = float(np.mean(correct[accepted])) if np.any(accepted) else 0.0
        rows.append(
            {
                "confidence_threshold": round(float(thr), 2),
                "coverage": round(cov, 4),
                "abstention_rate": round(1.0 - cov, 4),
                "accepted_count": int(np.sum(accepted)),
                "selective_accuracy": round(sel_acc, 4),
            }
        )
    return rows


def plot_reliability_diagram(
    uncal_metrics: Dict,
    cal_metrics: Dict,
    output_path: Path,
) -> None:
    """Plot before vs. after Temperature Scaling reliability diagram."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, metrics, title in [
        (axes[0], uncal_metrics, f"Uncalibrated (T=1.0, ECE={uncal_metrics['ece']:.3f})"),
        (
            axes[1],
            cal_metrics,
            f"Temp-Scaled (T={cal_metrics['temperature']:.2f}, ECE={cal_metrics['ece']:.3f})",
        ),
    ]:
        bins = metrics["bins"]
        centers = [(b["bin_low"] + b["bin_high"]) / 2.0 for b in bins]
        accs = [b["accuracy"] for b in bins]
        confs = [b["confidence"] for b in bins]
        width = 1.0 / len(bins)

        ax.bar(centers, accs, width=width * 0.9, alpha=0.75, edgecolor="#1e3a5f", label="Observed Accuracy")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
        # Highlight gap
        for c, a, cf, b in zip(centers, accs, confs, bins):
            if b["count"] > 0 and cf > a:
                ax.bar(c, cf - a, bottom=a, width=width * 0.9, color="salmon", alpha=0.45)

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=9)

    axes[0].set_ylabel("Accuracy")
    plt.suptitle("Confidence Calibration — Reliability Diagram (PlantDoc Test)", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
