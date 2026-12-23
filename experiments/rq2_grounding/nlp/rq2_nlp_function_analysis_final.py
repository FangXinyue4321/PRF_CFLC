#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ2 NLP Functional Grounding Analysis (Five Metrics)

Input:
    <workspace>/rq2/function_pairs.csv

Output:
    <workspace>/rq2/function_prf_results_nlp.xlsx

No dataset is reloaded here. The analysis consumes only validated
prediction and PRF caches from the pair manifest.
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path
import numpy as np
import pandas as pd

from analysis.similarity import cosine_similarity_batch

PAIR_PATH = Path(legacy_path('rq2/function_pairs.csv'))
SAVE_PATH = Path(legacy_path('rq2/function_prf_results_nlp.xlsx'))
EPS = 1e-12
EXPECTED_DATASETS = {"agnews", "mnli"}

OUTPUT_COLUMNS = [
    "pair_id", "dataset", "architecture",
    "model_A", "model_B",
    "augmentation_A", "augmentation_B",
    "checkpoint_A", "checkpoint_B", "pair_type",
    "accuracy_A", "accuracy_B", "accuracy_difference",
    "correctness_disagreement", "hard_prediction_disagreement",
    "confusion_js_divergence", "js_divergence", "CFLC",
    "num_samples", "num_classes",
    "prediction_path_A", "prediction_path_B",
    "prf_path_A", "prf_path_B",
]

REQUIRED_PAIR_COLUMNS = {
    "pair_id", "dataset", "architecture",
    "model_A", "model_B",
    "augmentation_A", "augmentation_B",
    "checkpoint_A", "checkpoint_B", "pair_type",
    "prediction_path_A", "prediction_path_B",
    "prf_path_A", "prf_path_B",
}


def scalar_string(data, key):
    if key not in data.files:
        return None
    value = np.asarray(data[key])
    if value.ndim != 0:
        return str(value)
    return str(value.item())


def load_prediction_cache(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Prediction cache not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = {"probs", "predictions", "labels", "accuracy"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(f"Missing prediction keys {sorted(missing)}: {path}")

        probs = np.asarray(data["probs"], dtype=np.float64)
        predictions = np.asarray(data["predictions"]).reshape(-1)
        labels = np.asarray(data["labels"]).reshape(-1)
        accuracy = float(np.asarray(data["accuracy"]).item())
        metadata = {
            key: scalar_string(data, key)
            for key in (
                "dataset", "architecture", "architecture_folder",
                "augmentation", "preprocessing", "model_path"
            )
            if key in data.files
        }

    if probs.ndim != 2:
        raise ValueError(f"Prediction probs must be 2-D, got {probs.shape}: {path}")
    n = probs.shape[0]
    if len(predictions) != n or len(labels) != n:
        raise ValueError(f"Prediction cache sample-count mismatch: {path}")
    if n == 0 or probs.shape[1] < 2:
        raise ValueError(f"Invalid prediction matrix shape {probs.shape}: {path}")
    if not np.isfinite(probs).all():
        raise ValueError(f"Prediction probabilities contain NaN/Inf: {path}")
    if not np.isfinite(accuracy):
        raise ValueError(f"Non-finite cached accuracy: {path}")

    # Recompute accuracy so corrupted/stale metadata cannot silently pass.
    recomputed = float(np.mean(predictions == labels))
    if not np.isclose(accuracy, recomputed, atol=1e-6, rtol=0.0):
        raise ValueError(
            f"Cached accuracy mismatch in {path}: {accuracy} vs recomputed {recomputed}"
        )

    return {
        "probs": probs,
        "predictions": predictions.astype(np.int64, copy=False),
        "labels": labels.astype(np.int64, copy=False),
        "accuracy": accuracy,
        "metadata": metadata,
    }


def load_prf_cache(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"PRF cache not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        if "prf" not in data.files:
            raise KeyError(f"Missing 'prf' key: {path}")
        prf = np.asarray(data["prf"], dtype=np.float64)
        metadata = {
            key: scalar_string(data, key)
            for key in (
                "dataset", "architecture", "architecture_folder",
                "augmentation", "preprocessing", "model_path", "param_name"
            )
            if key in data.files
        }

    if prf.ndim != 2:
        raise ValueError(f"PRF must be 2-D, got {prf.shape}: {path}")
    if prf.shape[0] == 0 or prf.shape[1] == 0:
        raise ValueError(f"Empty PRF matrix: {path}")
    if not np.isfinite(prf).all():
        raise ValueError(f"PRF contains NaN/Inf: {path}")

    return {"prf": prf, "metadata": metadata}


def validate_manifest(df):
    missing = REQUIRED_PAIR_COLUMNS - set(df.columns)
    if missing:
        raise KeyError(f"Missing pair-manifest columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Function pair manifest is empty.")
    bad_ds = set(df["dataset"].astype(str)) - EXPECTED_DATASETS
    if bad_ds:
        raise ValueError(f"Unexpected datasets: {sorted(bad_ds)}")
    if df["pair_id"].duplicated().any():
        raise ValueError("Duplicate pair IDs found.")


def validate_metadata(row, pred, prf, side):
    dataset = str(row["dataset"])
    architecture_folder = str(row["architecture"])
    augmentation = str(row[f"augmentation_{side}"])

    for kind, cache in (("prediction", pred), ("PRF", prf)):
        meta = cache["metadata"]
        if meta.get("dataset") is not None and meta["dataset"] != dataset:
            raise ValueError(
                f"{side} {kind} dataset mismatch: {meta['dataset']} != {dataset}"
            )
        if (
            meta.get("architecture_folder") is not None
            and meta["architecture_folder"] != architecture_folder
        ):
            raise ValueError(
                f"{side} {kind} architecture-folder mismatch: "
                f"{meta['architecture_folder']} != {architecture_folder}"
            )
        # Historical NLP caches may store augmentation="none".
        # Canonical augmentation identity comes from the manifest/path.
        cache_path = (
            Path(str(row[f"prediction_path_{side}"]))
            if kind == "prediction"
            else Path(str(row[f"prf_path_{side}"]))
        )
        if augmentation in {"aug1", "aug2"} and augmentation not in set(cache_path.parts):
            raise ValueError(
                f"{side} {kind} path does not contain expected augmentation "
                f"{augmentation}: {cache_path}"
            )

    # Do not compare free-text preprocessing descriptions literally.
    # The prediction and PRF generators used semantically equivalent but
    # differently worded descriptions. Sample alignment is instead enforced
    # by exact label-array equality and exact probability/PRF shape checks.


def validate_prediction_pair(pred_a, pred_b):
    if pred_a["probs"].shape != pred_b["probs"].shape:
        raise ValueError(
            f"Probability shape mismatch: {pred_a['probs'].shape} vs "
            f"{pred_b['probs'].shape}"
        )
    if pred_a["predictions"].shape != pred_b["predictions"].shape:
        raise ValueError("Hard-prediction shape mismatch.")
    if pred_a["labels"].shape != pred_b["labels"].shape:
        raise ValueError("Label shape mismatch.")
    if not np.array_equal(pred_a["labels"], pred_b["labels"]):
        raise ValueError(
            "Ground-truth label ordering differs between prediction caches. "
            "RQ2 requires identical evaluation sample order."
        )


def normalize_probability_rows(x):
    x = np.asarray(x, dtype=np.float64)
    if np.any(x < -1e-7):
        raise ValueError("Probability matrix contains negative values.")
    x = np.clip(x, EPS, None)
    row_sums = np.sum(x, axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("Probability row has non-positive mass.")
    return x / row_sums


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
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.shape != predictions.shape:
        raise ValueError("Label/prediction shape mismatch.")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("Ground-truth labels outside class range.")
    if np.any(predictions < 0) or np.any(predictions >= num_classes):
        raise ValueError("Predictions outside class range.")
    matrix = np.zeros((num_classes, num_classes), dtype=np.float64)
    np.add.at(matrix, (labels, predictions), 1.0)
    return matrix


def compute_confusion_js(labels, pred_a, pred_b, num_classes):
    cm_a = build_confusion_matrix(labels, pred_a, num_classes)
    cm_b = build_confusion_matrix(labels, pred_b, num_classes)
    support = np.sum(cm_a, axis=1)
    valid = support > 0
    if not np.any(valid):
        raise ValueError("No supported ground-truth class.")
    return float(np.mean(compute_rowwise_js(cm_a[valid], cm_b[valid])))


def analyze_pair(row):
    pred_path_a = Path(str(row["prediction_path_A"]))
    pred_path_b = Path(str(row["prediction_path_B"]))
    prf_path_a = Path(str(row["prf_path_A"]))
    prf_path_b = Path(str(row["prf_path_B"]))

    pred_a = load_prediction_cache(pred_path_a)
    pred_b = load_prediction_cache(pred_path_b)
    prf_a = load_prf_cache(prf_path_a)
    prf_b = load_prf_cache(prf_path_b)

    validate_metadata(row, pred_a, prf_a, "A")
    validate_metadata(row, pred_b, prf_b, "B")
    validate_prediction_pair(pred_a, pred_b)

    pa, pb = pred_a["probs"], pred_b["probs"]
    ra, rb = prf_a["prf"], prf_b["prf"]

    if ra.shape != rb.shape:
        raise ValueError(f"PRF shape mismatch: {ra.shape} vs {rb.shape}")
    if ra.shape != pa.shape or rb.shape != pb.shape:
        raise ValueError(
            f"PRF/prediction shape mismatch: "
            f"A {ra.shape}/{pa.shape}; B {rb.shape}/{pb.shape}"
        )

    labels = pred_a["labels"]
    hard_a = pred_a["predictions"]
    hard_b = pred_b["predictions"]
    num_classes = pa.shape[1]

    accuracy_a = pred_a["accuracy"]
    accuracy_b = pred_b["accuracy"]
    accuracy_difference = float(abs(accuracy_a - accuracy_b))
    correctness_disagreement = float(
        np.mean((hard_a == labels) != (hard_b == labels))
    )
    hard_prediction_disagreement = float(np.mean(hard_a != hard_b))
    confusion_js_divergence = compute_confusion_js(
        labels, hard_a, hard_b, num_classes
    )
    js_divergence = float(np.mean(compute_rowwise_js(pa, pb)))
    cflc = float(np.mean(cosine_similarity_batch(ra, rb)))

    return {
        "pair_id": row["pair_id"],
        "dataset": row["dataset"],
        "architecture": row["architecture"],
        "model_A": row["model_A"],
        "model_B": row["model_B"],
        "augmentation_A": row["augmentation_A"],
        "augmentation_B": row["augmentation_B"],
        "checkpoint_A": row["checkpoint_A"],
        "checkpoint_B": row["checkpoint_B"],
        "pair_type": row["pair_type"],
        "accuracy_A": accuracy_a,
        "accuracy_B": accuracy_b,
        "accuracy_difference": accuracy_difference,
        "correctness_disagreement": correctness_disagreement,
        "hard_prediction_disagreement": hard_prediction_disagreement,
        "confusion_js_divergence": confusion_js_divergence,
        "js_divergence": js_divergence,
        "CFLC": cflc,
        "num_samples": int(pa.shape[0]),
        "num_classes": int(num_classes),
        "prediction_path_A": str(pred_path_a),
        "prediction_path_B": str(pred_path_b),
        "prf_path_A": str(prf_path_a),
        "prf_path_B": str(prf_path_b),
    }


def save_results(results, failed):
    if not results:
        return
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
    with pd.ExcelWriter(SAVE_PATH, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="pair_results", index=False)
        if failed:
            pd.DataFrame(failed).to_excel(
                writer, sheet_name="failed_pairs", index=False
            )


def main():
    print("=" * 78)
    print("RQ2 NLP FUNCTION ANALYSIS - FIVE FUNCTIONAL METRICS")
    print("=" * 78)

    if not PAIR_PATH.is_file():
        raise FileNotFoundError(f"Pair manifest not found: {PAIR_PATH}")

    pair_df = pd.read_csv(PAIR_PATH)
    validate_manifest(pair_df)
    print(f"Found {len(pair_df)} validated NLP function pairs.")

    results, failed = [], []
    groups = list(pair_df.groupby(["dataset", "architecture"], sort=False))

    for gi, ((dataset, architecture), group_df) in enumerate(groups, start=1):
        print("\n" + "=" * 78)
        print(f"GROUP {gi}/{len(groups)}: {dataset} / {architecture}")
        print(f"Pairs: {len(group_df)}")
        print("=" * 78)

        for li, (_, row) in enumerate(group_df.iterrows(), start=1):
            print(f"\nPAIR {li}/{len(group_df)}: {row['pair_id']}")
            try:
                result = analyze_pair(row)
                results.append(result)
                print(f"  samples              : {result['num_samples']}")
                print(f"  classes              : {result['num_classes']}")
                print(f"  accuracy diff        : {result['accuracy_difference']:.6f}")
                print(f"  correctness disagree : {result['correctness_disagreement']:.6f}")
                print(f"  hard disagree        : {result['hard_prediction_disagreement']:.6f}")
                print(f"  confusion JS         : {result['confusion_js_divergence']:.6f}")
                print(f"  sample-wise JS       : {result['js_divergence']:.6f}")
                print(f"  CFLC                 : {result['CFLC']:.6f}")
            except Exception as e:
                print(f"  [ERROR] {type(e).__name__}: {e}")
                failed.append({
                    "pair_id": row["pair_id"],
                    "dataset": dataset,
                    "architecture": architecture,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                })

        save_results(results, failed)
        print(
            f"\n[GROUP SAVED] total success={len(results)}, "
            f"failed={len(failed)} -> {SAVE_PATH}"
        )

    if not results:
        raise RuntimeError("No function pair was analyzed successfully.")

    save_results(results, failed)
    print("\n" + "=" * 78)
    print("RQ2 NLP FUNCTION ANALYSIS FINISHED")
    print("=" * 78)
    print(f"Successful pairs : {len(results)}")
    print(f"Failed pairs     : {len(failed)}")
    print(f"Saved to         : {SAVE_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    main()
