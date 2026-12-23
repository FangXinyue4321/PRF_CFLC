#!/usr/bin/env python3
"""
RQ4 Step 2: Compute pairwise functional distances under common corruptions.

This script DOES NOT load model .pth files and DOES NOT use GPU.
It reads already-created corruption prediction caches.

Fixed pair universe:
    CIFAR-10       153
    CIFAR-100      153
    TinyImageNet    66
    Total          372

Conditions:
    4 corruptions x 5 severities = 20 per dataset

Functional measures (same definitions as RQ3):
    accuracy_difference
    correctness_disagreement
    hard_prediction_disagreement
    confusion_js_divergence
    js_divergence

Expected cache layout
---------------------
<workspace>/saved_predictions/rq4_corruption/
  cifar10/
    gaussian_noise/
      severity1/
        resnet18/aug1/model1/final_predictions.npz
        ...
  ...

If your existing cache uses "severity_1" instead of "severity1",
the resolver below also accepts that form, plus "1".
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path
import numpy as np
import pandas as pd

PAIR_PATH = Path(legacy_path('rq3/function_extended_pairs.csv'))
CACHE_ROOT = Path(legacy_path('saved_predictions/rq4_corruption'))
OUT_ROOT = Path(legacy_path('rq4'))
OUT_PATH = OUT_ROOT / "corruption_function_results.xlsx"

DATASETS = ["cifar10", "cifar100", "tinyimagenet"]
CORRUPTIONS = [
    "gaussian_noise",
    "motion_blur",
    "fog",
    "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]
EXPECTED_COUNTS = {"cifar10": 153, "cifar100": 153, "tinyimagenet": 66}
EPS = 1e-12

META_COLUMNS = [
    "pair_id", "dataset",
    "architecture_A", "architecture_B",
    "model_A", "model_B",
    "augmentation_A", "augmentation_B",
    "checkpoint_A", "checkpoint_B",
    "same_architecture", "same_augmentation",
    "architecture_relation", "augmentation_relation",
    "pair_type",
]

RESULT_COLUMNS = META_COLUMNS + [
    "corruption", "severity",
    "accuracy_A", "accuracy_B",
    "accuracy_difference",
    "correctness_disagreement",
    "hard_prediction_disagreement",
    "confusion_js_divergence",
    "js_divergence",
    "prediction_path_A", "prediction_path_B",
]


def load_prediction_cache(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        required = {"probs", "predictions", "labels", "accuracy"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(f"{path}: missing cache keys {sorted(missing)}")

        probs = np.asarray(data["probs"], dtype=np.float64)
        predictions = np.asarray(data["predictions"]).reshape(-1)
        labels = np.asarray(data["labels"]).reshape(-1)
        accuracy = float(np.asarray(data["accuracy"]).reshape(-1)[0])

    if probs.ndim != 2:
        raise ValueError(f"{path}: probs must be 2-D, got {probs.shape}")
    if len(predictions) != probs.shape[0] or len(labels) != probs.shape[0]:
        raise ValueError(f"{path}: sample-count mismatch")

    return {
        "probs": probs,
        "predictions": predictions,
        "labels": labels,
        "accuracy": accuracy,
    }


def resolve_cache_path(row, side, corruption, severity):
    arch = str(row[f"architecture_{side}"])
    aug = str(row[f"augmentation_{side}"])
    model = str(row[f"model_{side}"])
    checkpoint = str(row[f"checkpoint_{side}"])
    dataset = str(row["dataset"])

    filename = f"{checkpoint}_predictions.npz"

    candidates = [
        CACHE_ROOT / dataset / corruption / f"severity{severity}" / arch / aug / model / filename,
        CACHE_ROOT / dataset / corruption / f"severity_{severity}" / arch / aug / model / filename,
        CACHE_ROOT / dataset / corruption / str(severity) / arch / aug / model / filename,
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Corruption prediction cache not found.\n"
        f"pair={row['pair_id']} side={side} corruption={corruption} severity={severity}\n"
        "Tried:\n  " + "\n  ".join(str(p) for p in candidates)
    )


def validate_prediction_pair(a, b, path_a, path_b):
    if a["probs"].shape != b["probs"].shape:
        raise ValueError(f"Probability shape mismatch:\n{path_a}\n{path_b}")
    if a["predictions"].shape != b["predictions"].shape:
        raise ValueError("Prediction shape mismatch")
    if a["labels"].shape != b["labels"].shape:
        raise ValueError("Label shape mismatch")
    if not np.array_equal(a["labels"], b["labels"]):
        raise ValueError(
            "Ground-truth label ordering differs between paired caches:\n"
            f"{path_a}\n{path_b}"
        )


def compute_accuracy_difference(a, b):
    return float(abs(a - b))


def compute_correctness_disagreement(pred_a, pred_b, labels):
    return float(np.mean((pred_a == labels) != (pred_b == labels)))


def compute_hard_prediction_disagreement(pred_a, pred_b):
    return float(np.mean(pred_a != pred_b))


def normalize_probability_rows(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, EPS, None)
    return x / np.sum(x, axis=1, keepdims=True)


def compute_rowwise_js(p, q):
    if p.shape != q.shape:
        raise ValueError(f"JSD input shape mismatch: {p.shape} vs {q.shape}")
    p = normalize_probability_rows(p)
    q = normalize_probability_rows(q)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p) - np.log(m)), axis=1)
    kl_qm = np.sum(q * (np.log(q) - np.log(m)), axis=1)
    return 0.5 * kl_pm + 0.5 * kl_qm


def build_confusion_matrix(labels, predictions, num_classes):
    labels = np.asarray(labels).astype(np.int64, copy=False)
    predictions = np.asarray(predictions).astype(np.int64, copy=False)

    if labels.shape != predictions.shape:
        raise ValueError("Label / prediction shape mismatch")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("Ground-truth labels outside valid class range")
    if np.any(predictions < 0) or np.any(predictions >= num_classes):
        raise ValueError("Predictions outside valid class range")

    matrix = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(matrix, (labels, predictions), 1.0)
    return matrix


def compute_confusion_js_divergence(labels, pred_a, pred_b, num_classes):
    cm_a = build_confusion_matrix(labels, pred_a, num_classes)
    cm_b = build_confusion_matrix(labels, pred_b, num_classes)
    valid_rows = np.sum(cm_a, axis=1) > 0
    if not np.any(valid_rows):
        raise ValueError("No valid ground-truth classes for confusion JSD")
    return float(np.mean(compute_rowwise_js(cm_a[valid_rows], cm_b[valid_rows])))


def compute_js_divergence(probs_a, probs_b):
    return float(np.mean(compute_rowwise_js(probs_a, probs_b)))


def save_results(rows):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="pair_results", index=False)

        if not df.empty:
            summary = (
                df.groupby(["dataset", "corruption", "severity"], dropna=False)
                .agg(
                    n_pairs=("pair_id", "size"),
                    mean_accuracy_A=("accuracy_A", "mean"),
                    mean_accuracy_B=("accuracy_B", "mean"),
                    mean_accuracy_difference=("accuracy_difference", "mean"),
                    mean_correctness_disagreement=("correctness_disagreement", "mean"),
                    mean_hard_prediction_disagreement=("hard_prediction_disagreement", "mean"),
                    mean_confusion_js_divergence=("confusion_js_divergence", "mean"),
                    mean_js_divergence=("js_divergence", "mean"),
                )
                .reset_index()
            )
            summary.to_excel(writer, sheet_name="condition_summary", index=False)


def load_existing():
    if not OUT_PATH.exists():
        return [], set()

    old = pd.read_excel(OUT_PATH, sheet_name="pair_results")
    rows = old.to_dict("records")
    done = set(
        zip(
            old["pair_id"].astype(str),
            old["corruption"].astype(str),
            old["severity"].astype(int),
        )
    )
    print(f"Resume mode: loaded {len(rows)} existing rows.")
    return rows, done


def main():
    if not PAIR_PATH.exists():
        raise FileNotFoundError(PAIR_PATH)
    if not CACHE_ROOT.exists():
        raise FileNotFoundError(CACHE_ROOT)

    pairs = pd.read_csv(PAIR_PATH)
    pairs = pairs[pairs["dataset"].isin(DATASETS)].copy()

    if pairs["pair_id"].duplicated().any():
        raise ValueError("Duplicate pair_id in pair manifest")

    for dataset, expected in EXPECTED_COUNTS.items():
        got = int((pairs["dataset"] == dataset).sum())
        if got != expected:
            raise ValueError(f"{dataset}: expected {expected} pairs, got {got}")

    rows, done = load_existing()

    print("=" * 80)
    print("RQ4 CORRUPTION FUNCTION ANALYSIS")
    print("=" * 80)
    print(f"Pairs      : {len(pairs)}")
    print(f"Conditions : {len(DATASETS) * len(CORRUPTIONS) * len(SEVERITIES)}")
    print("GPU/model inference: NOT USED")

    # Cache only within one condition to control RAM.
    for dataset in DATASETS:
        dataset_pairs = pairs[pairs["dataset"] == dataset].reset_index(drop=True)

        for corruption in CORRUPTIONS:
            for severity in SEVERITIES:
                print("\n" + "-" * 80)
                print(f"{dataset} | {corruption} | severity={severity}")
                print("-" * 80)

                memory_cache = {}
                added = 0

                for _, row in dataset_pairs.iterrows():
                    key = (str(row["pair_id"]), corruption, severity)
                    if key in done:
                        continue

                    path_a = resolve_cache_path(row, "A", corruption, severity)
                    path_b = resolve_cache_path(row, "B", corruption, severity)

                    ka, kb = str(path_a), str(path_b)
                    if ka not in memory_cache:
                        memory_cache[ka] = load_prediction_cache(path_a)
                    if kb not in memory_cache:
                        memory_cache[kb] = load_prediction_cache(path_b)

                    a = memory_cache[ka]
                    b = memory_cache[kb]
                    validate_prediction_pair(a, b, path_a, path_b)

                    num_classes = a["probs"].shape[1]

                    result = {c: row[c] for c in META_COLUMNS}
                    result.update({
                        "corruption": corruption,
                        "severity": severity,
                        "accuracy_A": a["accuracy"],
                        "accuracy_B": b["accuracy"],
                        "accuracy_difference":
                            compute_accuracy_difference(a["accuracy"], b["accuracy"]),
                        "correctness_disagreement":
                            compute_correctness_disagreement(
                                a["predictions"], b["predictions"], a["labels"]
                            ),
                        "hard_prediction_disagreement":
                            compute_hard_prediction_disagreement(
                                a["predictions"], b["predictions"]
                            ),
                        "confusion_js_divergence":
                            compute_confusion_js_divergence(
                                a["labels"], a["predictions"], b["predictions"], num_classes
                            ),
                        "js_divergence":
                            compute_js_divergence(a["probs"], b["probs"]),
                        "prediction_path_A": str(path_a),
                        "prediction_path_B": str(path_b),
                    })

                    rows.append(result)
                    done.add(key)
                    added += 1

                # Incremental save after every complete condition.
                save_results(rows)
                print(f"Added {added} rows; total saved={len(rows)}")

    expected_total = sum(EXPECTED_COUNTS.values()) * len(CORRUPTIONS) * len(SEVERITIES)
    if len(rows) != expected_total:
        raise ValueError(
            f"Final row count mismatch: expected {expected_total}, got {len(rows)}"
        )

    print("\nDONE")
    print(f"Expected/saved rows: {expected_total}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
