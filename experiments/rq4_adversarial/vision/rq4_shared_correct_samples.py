#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RQ4 adversarial experiment preparation:
Find the clean-test samples that are correctly classified by ALL designated
source models of each dataset.

Outputs (default):
  <workspace>/rq4/adversarial/shared_correct/
    shared_correct_summary.txt
    shared_correct_summary.csv
    cifar10_shared_correct.npz
    cifar100_shared_correct.npz
    tinyimagenet_shared_correct.npz

Each NPZ stores:
  sample_indices      : indices in the ORIGINAL clean test set
  labels              : ground-truth labels at those indices
  source_names        : source architecture names
  source_predictions  : shape [n_sources, n_shared]
  source_correct_mask : all True for saved samples (sanity/reference)

IMPORTANT:
This script intentionally uses existing CLEAN prediction caches instead of
reloading models and datasets. That guarantees the selected sample indices are
aligned with the clean predictions already used by the project and makes the
selection fast/reproducible.

The script searches several common clean-cache locations and validates that
all source caches within a dataset have identical labels/order.
"""

from __future__ import annotations
from project_paths import legacy_path, input_root, runtime_root

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# =============================================================================
# Configuration
# =============================================================================

MODEL_ROOT = Path(legacy_path('saved_models'))
PREDICTION_ROOT = Path(legacy_path('saved_predictions'))
OUTPUT_DIR = Path(legacy_path('rq4/adversarial/shared_correct'))

# User-designated source models. final.pth is implicit.
SOURCES: Dict[str, List[Tuple[str, Path]]] = {
    "cifar10": [
        ("densenet40", MODEL_ROOT / "cifar10/densenet40/aug1/model1/final.pth"),
        ("resnet18", MODEL_ROOT / "cifar10/resnet18/aug1/model1/final.pth"),
        ("vgg11", MODEL_ROOT / "cifar10/vgg11/aug1/model1/final.pth"),
    ],
    "cifar100": [
        ("densenet121", MODEL_ROOT / "cifar100/densenet121/aug1/model1/final.pth"),
        ("resnet34", MODEL_ROOT / "cifar100/resnet34/aug1/model1/final.pth"),
        ("vgg16", MODEL_ROOT / "cifar100/vgg16/aug1/model1/final.pth"),
    ],
    "tinyimagenet": [
        ("vit_tiny", MODEL_ROOT / "tinyimagenet/vit_tiny/aug1/model1/final.pth"),
        ("resnet50", MODEL_ROOT / "tinyimagenet/resnet50/aug1/model1/final.pth"),
    ],
}


# =============================================================================
# Cache discovery/loading
# =============================================================================

def candidate_cache_paths(dataset: str, arch: str) -> List[Path]:
    """Return plausible clean prediction-cache paths, most specific first."""
    rels = [
        # Most likely project layouts
        Path(dataset) / arch / "aug1/model1/final_predictions.npz",
        Path(dataset) / arch / "aug1/model1/final.npz",
        Path(dataset) / arch / "aug1/model1/predictions.npz",
        Path(dataset) / arch / "aug1/model1/final_model_predictions.npz",
        # Sometimes a clean/ subdirectory is used
        Path("clean") / dataset / arch / "aug1/model1/final_predictions.npz",
        Path("clean") / dataset / arch / "aug1/model1/final.npz",
        # RQ2/RQ3 cache roots occasionally retain a task subdirectory
        Path("rq2") / dataset / arch / "aug1/model1/final_predictions.npz",
        Path("rq3") / dataset / arch / "aug1/model1/final_predictions.npz",
    ]
    return [PREDICTION_ROOT / r for r in rels]


def recursive_find_cache(dataset: str, arch: str) -> List[Path]:
    """Fallback: recursively find plausible NPZ files under saved_predictions."""
    if not PREDICTION_ROOT.exists():
        return []

    matches = []
    dataset_l = dataset.lower()
    arch_l = arch.lower()

    for p in PREDICTION_ROOT.rglob("*.npz"):
        s = str(p).lower()
        if dataset_l not in s or arch_l not in s:
            continue
        if "aug1" not in s or "model1" not in s:
            continue
        # Exclude RQ4 corruption/adversarial caches: we want clean predictions.
        if "rq4_corruption" in s or "corruption" in s or "adversarial" in s:
            continue
        if "final" in p.name.lower() or "prediction" in p.name.lower():
            matches.append(p)

    # Prefer shorter paths / filenames containing final_predictions.
    matches.sort(key=lambda p: (
        0 if p.name == "final_predictions.npz" else 1,
        len(str(p)),
        str(p),
    ))
    return matches


def find_prediction_cache(dataset: str, arch: str) -> Path:
    for p in candidate_cache_paths(dataset, arch):
        if p.is_file():
            return p

    fallback = recursive_find_cache(dataset, arch)
    if len(fallback) == 1:
        return fallback[0]
    if len(fallback) > 1:
        print(f"[WARN] Multiple possible clean caches for {dataset}/{arch}; using:")
        print(f"       {fallback[0]}")
        print("       Other candidates:")
        for p in fallback[1:6]:
            print(f"         - {p}")
        return fallback[0]

    searched = "\n".join(f"  - {p}" for p in candidate_cache_paths(dataset, arch))
    raise FileNotFoundError(
        f"Cannot find CLEAN prediction cache for {dataset}/{arch}.\n"
        f"Tried:\n{searched}\n"
        f"Also recursively searched {PREDICTION_ROOT}.\n\n"
        "If your clean prediction caches use a different layout, edit "
        "candidate_cache_paths() near the top of this script."
    )


def load_prediction_cache(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)

        pred_key = None
        for k in ("predictions", "preds", "prediction", "y_pred"):
            if k in keys:
                pred_key = k
                break

        label_key = None
        for k in ("labels", "targets", "target", "y_true"):
            if k in keys:
                label_key = k
                break

        # If hard predictions are absent but probabilities/logits exist, derive them.
        if pred_key is not None:
            preds = np.asarray(z[pred_key]).reshape(-1).astype(np.int64)
        else:
            score_key = None
            for k in ("probs", "probabilities", "logits", "outputs"):
                if k in keys:
                    score_key = k
                    break
            if score_key is None:
                raise KeyError(
                    f"{path} contains keys {sorted(keys)}, but no predictions/probs/logits."
                )
            scores = np.asarray(z[score_key])
            if scores.ndim != 2:
                raise ValueError(f"Expected 2-D scores in {path}, got {scores.shape}")
            preds = np.argmax(scores, axis=1).astype(np.int64)

        if label_key is None:
            raise KeyError(
                f"{path} contains keys {sorted(keys)}, but no labels/targets."
            )
        labels = np.asarray(z[label_key]).reshape(-1).astype(np.int64)

    if len(preds) != len(labels):
        raise ValueError(
            f"Length mismatch in {path}: predictions={len(preds)}, labels={len(labels)}"
        )

    return preds, labels


# =============================================================================
# Main analysis
# =============================================================================

def analyze_dataset(dataset: str, sources: List[Tuple[str, Path]]) -> dict:
    print("\n" + "=" * 80)
    print(f"DATASET: {dataset}")
    print("=" * 80)

    all_preds = []
    reference_labels = None
    source_names = []
    source_rows = []

    for arch, model_path in sources:
        source_names.append(arch)

        if model_path.is_file():
            model_status = "OK"
        else:
            # The model itself is not needed for this script, but warn because it will
            # be needed in the next adversarial-generation step.
            model_status = "MISSING (cache analysis can still continue)"

        cache_path = find_prediction_cache(dataset, arch)
        preds, labels = load_prediction_cache(cache_path)

        if reference_labels is None:
            reference_labels = labels
        else:
            if labels.shape != reference_labels.shape:
                raise ValueError(
                    f"Label shape mismatch for {dataset}/{arch}: "
                    f"{labels.shape} vs {reference_labels.shape}"
                )
            if not np.array_equal(labels, reference_labels):
                mismatch = int(np.sum(labels != reference_labels))
                raise ValueError(
                    f"Label/order mismatch for {dataset}/{arch}: "
                    f"{mismatch} positions differ. Do NOT intersect these caches."
                )

        correct = preds == labels
        n_correct = int(correct.sum())
        acc = float(correct.mean())
        all_preds.append(preds)

        source_rows.append({
            "dataset": dataset,
            "source_architecture": arch,
            "model_path": str(model_path),
            "model_status": model_status,
            "prediction_cache": str(cache_path),
            "n_total": len(labels),
            "n_correct": n_correct,
            "accuracy": acc,
        })

        print(f"Source       : {arch}")
        print(f"Model        : {model_path}")
        print(f"Model status : {model_status}")
        print(f"Clean cache  : {cache_path}")
        print(f"Accuracy     : {n_correct}/{len(labels)} = {acc:.6f}")
        print("-" * 80)

    preds_matrix = np.stack(all_preds, axis=0)  # [n_sources, N]
    labels = reference_labels
    correct_matrix = preds_matrix == labels[None, :]
    shared_mask = np.all(correct_matrix, axis=0)
    shared_indices = np.flatnonzero(shared_mask).astype(np.int64)
    shared_labels = labels[shared_indices]
    shared_preds = preds_matrix[:, shared_indices]

    n_total = int(len(labels))
    n_shared = int(len(shared_indices))
    shared_ratio = n_shared / n_total if n_total else float("nan")

    # Sanity check: all saved predictions must equal ground truth.
    if n_shared > 0 and not np.all(shared_preds == shared_labels[None, :]):
        raise AssertionError("Internal error: shared subset contains an incorrect source prediction.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OUTPUT_DIR / f"{dataset}_shared_correct.npz"
    np.savez_compressed(
        npz_path,
        sample_indices=shared_indices,
        labels=shared_labels.astype(np.int64),
        source_names=np.asarray(source_names, dtype="U64"),
        source_predictions=shared_preds.astype(np.int64),
        source_correct_mask=np.ones((len(source_names), n_shared), dtype=bool),
        n_total=np.asarray(n_total, dtype=np.int64),
        n_shared=np.asarray(n_shared, dtype=np.int64),
    )

    print(f"SHARED CORRECT: {n_shared}/{n_total} = {shared_ratio:.6f} ({100*shared_ratio:.2f}%)")
    print(f"Saved subset : {npz_path}")

    return {
        "dataset": dataset,
        "n_sources": len(source_names),
        "source_names": source_names,
        "n_total": n_total,
        "n_shared_correct": n_shared,
        "shared_ratio": shared_ratio,
        "npz_path": str(npz_path),
        "source_rows": source_rows,
    }


def write_outputs(results: List[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Machine-friendly CSV summary.
    csv_path = OUTPUT_DIR / "shared_correct_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset",
            "n_sources",
            "source_architectures",
            "n_total",
            "n_shared_correct",
            "shared_ratio",
            "shared_percent",
            "subset_npz",
        ])
        for r in results:
            writer.writerow([
                r["dataset"],
                r["n_sources"],
                ";".join(r["source_names"]),
                r["n_total"],
                r["n_shared_correct"],
                f'{r["shared_ratio"]:.10f}',
                f'{100*r["shared_ratio"]:.4f}',
                r["npz_path"],
            ])

    # Human-readable TXT report with source-level details.
    txt_path = OUTPUT_DIR / "shared_correct_summary.txt"
    lines = []
    lines.append("RQ4 ADVERSARIAL SHARED-CORRECT SAMPLE SUMMARY")
    lines.append("=" * 72)
    lines.append("")
    lines.append(
        "Definition: a sample is retained only if every designated source model "
        "for that dataset predicts the clean sample correctly."
    )
    lines.append("")

    for r in results:
        lines.append(f'Dataset: {r["dataset"]}')
        lines.append(f'Sources: {", ".join(r["source_names"])}')
        lines.append(f'Total clean samples: {r["n_total"]}')
        lines.append(
            f'Shared-correct samples: {r["n_shared_correct"]} '
            f'({100*r["shared_ratio"]:.2f}%)'
        )
        lines.append(f'Saved subset: {r["npz_path"]}')
        lines.append("Source details:")
        for s in r["source_rows"]:
            lines.append(
                f'  - {s["source_architecture"]}: '
                f'{s["n_correct"]}/{s["n_total"]} '
                f'(acc={s["accuracy"]:.6f})'
            )
            lines.append(f'    model: {s["model_path"]}')
            lines.append(f'    cache: {s["prediction_cache"]}')
        lines.append("-" * 72)
        lines.append("")

    lines.append("NEXT-STEP USAGE")
    lines.append("=" * 72)
    lines.append(
        "Load <dataset>_shared_correct.npz and use sample_indices to select the "
        "same original clean-test images before generating FGSM/PGD examples."
    )
    lines.append(
        "All source architectures must attack exactly these same original sample "
        "indices so source conditions differ by attack/source model, not by sample set."
    )

    txt_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 80)
    print("OUTPUT FILES")
    print("=" * 80)
    print(f"TXT summary : {txt_path}")
    print(f"CSV summary : {csv_path}")
    for r in results:
        print(f"Subset NPZ  : {r['npz_path']}")


def main() -> None:
    print("=" * 80)
    print("RQ4 ADVERSARIAL: SHARED CLEAN-CORRECT SAMPLE SELECTION")
    print("=" * 80)
    print(f"Prediction root : {PREDICTION_ROOT}")
    print(f"Output dir      : {OUTPUT_DIR}")
    print("Selection rule  : correct for ALL designated source models")

    results = []
    for dataset, sources in SOURCES.items():
        results.append(analyze_dataset(dataset, sources))

    write_outputs(results)

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    for r in results:
        print(
            f'{r["dataset"]:14s} | sources={r["n_sources"]} | '
            f'shared={r["n_shared_correct"]:6d}/{r["n_total"]:6d} '
            f'({100*r["shared_ratio"]:6.2f}%)'
        )
    print("=" * 80)
    print("COMPLETE")


if __name__ == "__main__":
    main()
