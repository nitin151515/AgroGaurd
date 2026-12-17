"""Audit PlantDoc dataset for corruption, class imbalance, and split leakage."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from agroguard.data.datasets import build_clean_plantdoc_splits, save_split_manifest
from agroguard.data.taxonomy import PLANTDOC_CLASSES


def main() -> None:
    plantdoc_root = Path("data/PlantDoc-Dataset")
    manifest = build_clean_plantdoc_splits(
        plantdoc_root=plantdoc_root,
        val_ratio=0.2,
        seed=42,
        hamming_threshold=4,
        remove_train_test_leakage=True,
    )
    save_split_manifest(manifest, Path("results/plantdoc_splits.json"))

    # Save concise audit summary (without all sample paths)
    summary = {
        k: v for k, v in manifest.items() if k != "splits"
    }
    for sp in ("train", "val", "test"):
        counts = Counter(e["label_name"] for e in manifest["splits"][sp])
        summary[f"{sp}_class_distribution"] = {
            cls: counts.get(cls, 0) for cls in PLANTDOC_CLASSES
        }

    Path("results").mkdir(parents=True, exist_ok=True)
    with Path("results/data_audit.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("=== PlantDoc Data Audit ===")
    print("Raw counts:", manifest["raw_counts"])
    print("Raw exact cross-split overlaps:", manifest["raw_audit"]["exact_cross_split_count"])
    print("Raw near cross-split overlaps (dHash <= 4):", manifest["raw_audit"]["near_cross_split_count"])
    print("Raw within-split exact dups:", manifest["raw_audit"]["within_split_exact_duplicates"])
    print("Raw within-split near dups:", manifest["raw_audit"]["within_split_near_duplicates"])
    print("Removed train->test leaks:", len(manifest["removed_train_test_leaks"]))
    print("Removed within-train exact dups:", manifest["removed_within_train_exact_dups"])
    print("Clean counts:", manifest["clean_counts"])
    print("Clean exact cross-split overlaps:", manifest["clean_audit"]["exact_cross_split_count"])
    print("Clean near cross-split overlaps:", manifest["clean_audit"]["near_cross_split_count"])


if __name__ == "__main__":
    main()
