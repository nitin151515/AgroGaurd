"""Classification metrics, confusion matrix generation, and inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from agroguard.data.taxonomy import PLANTDOC_CLASSES


@torch.no_grad()
def collect_logits_and_labels(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    logit_subset_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (logits, labels) as numpy arrays."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in loader:
        pv = batch["pixel_values"].to(device)
        labels = batch["labels"].cpu().numpy()
        out = model(pv)
        logits = out.logits if hasattr(out, "logits") else out
        if logit_subset_indices is not None:
            logits = logits[:, list(logit_subset_indices)]
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels)
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def compute_classification_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str] = PLANTDOC_CLASSES,
) -> Dict:
    """Compute Accuracy, Macro/Weighted Precision/Recall/F1, NLL, and per-class report."""
    probs = F.softmax(torch.from_numpy(logits), dim=1).numpy()
    preds = np.argmax(logits, axis=1)

    nll = float(
        F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels).long()).item()
    )
    acc = float(accuracy_score(labels, preds))

    num_classes = len(class_names)
    all_label_ids = list(range(num_classes))
    present_label_ids = sorted(set(int(x) for x in labels))

    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    m_prec_all, m_rec_all, m_f1_all, _ = precision_recall_fscore_support(
        labels, preds, labels=all_label_ids, average="macro", zero_division=0
    )
    m_prec_pres, m_rec_pres, m_f1_pres, _ = precision_recall_fscore_support(
        labels, preds, labels=present_label_ids, average="macro", zero_division=0
    )

    per_class = classification_report(
        labels,
        preds,
        labels=all_label_ids,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(labels, preds, labels=all_label_ids)

    return {
        "num_samples": int(len(labels)),
        "accuracy": acc,
        "loss_nll": nll,
        "weighted_precision": float(w_prec),
        "weighted_recall": float(w_rec),
        "weighted_f1": float(w_f1),
        "macro_precision": float(m_prec_all),
        "macro_recall": float(m_rec_all),
        "macro_f1": float(m_f1_all),
        "macro_precision_present": float(m_prec_pres),
        "macro_recall_present": float(m_rec_pres),
        "macro_f1_present": float(m_f1_pres),
        "present_classes": len(present_label_ids),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "probs": probs,
        "preds": preds,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    output_path: Path,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> None:
    """Save a readable confusion matrix heatmap to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=np.float32)
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        plot_data = cm_arr / row_sums
        fmt = ".2f"
    else:
        plot_data = cm_arr
        fmt = "d"

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        plot_data,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
        annot=False,
        fmt=fmt,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.xticks(rotation=65, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
