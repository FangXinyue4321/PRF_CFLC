"""
RQ2 Functional Grounding Analysis (Five Metrics)

For every model pair in:
    <workspace>/rq2/function_pairs.csv

compute the same five functional/behavioral measures used by RQ3:
    1. accuracy_difference
    2. correctness_disagreement
    3. hard_prediction_disagreement
    4. confusion_js_divergence
    5. js_divergence

and PRF similarity:
    6. CFLC

Output:
    <workspace>/rq2/function_prf_results.xlsx
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.similarity import cosine_similarity_batch


PAIR_PATH = Path(legacy_path('rq2/function_pairs.csv'))
SAVE_PATH = Path(legacy_path('rq2/function_prf_results.xlsx'))

EPS = 1e-12


OUTPUT_COLUMNS = [
    "pair_id",
    "dataset",
    "architecture",
    "model_A",
    "model_B",
    "augmentation_A",
    "augmentation_B",
    "checkpoint_A",
    "checkpoint_B",
    "pair_type",
    "accuracy_A",
    "accuracy_B",
    "accuracy_difference",
    "correctness_disagreement",
    "hard_prediction_disagreement",
    "confusion_js_divergence",
    "js_divergence",
    "CFLC",
    "prediction_path_A",
    "prediction_path_B",
    "prf_path_A",
    "prf_path_B",
]


def load_prediction_cache(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Prediction cache not found:\n{path}"
        )

    with np.load(path, allow_pickle=False) as data:
        required = {
            "probs",
            "predictions",
            "labels",
            "accuracy",
        }

        missing = required - set(data.files)

        if missing:
            raise KeyError(
                f"Missing prediction-cache keys "
                f"{sorted(missing)} in:\n{path}"
            )

        probs = np.asarray(
            data["probs"],
            dtype=np.float64,
        )

        predictions = np.asarray(
            data["predictions"]
        ).reshape(-1)

        labels = np.asarray(
            data["labels"]
        ).reshape(-1)

        accuracy = float(
            np.asarray(
                data["accuracy"]
            ).item()
        )

    if probs.ndim != 2:
        raise ValueError(
            "Prediction probabilities must be a 2-D array, "
            f"got {probs.shape} in:\n{path}"
        )

    if len(predictions) != probs.shape[0]:
        raise ValueError(
            "Prediction-count / probability-count mismatch "
            f"in:\n{path}"
        )

    if len(labels) != probs.shape[0]:
        raise ValueError(
            "Label-count / probability-count mismatch "
            f"in:\n{path}"
        )

    return {
        "probs": probs,
        "predictions": predictions,
        "labels": labels,
        "accuracy": accuracy,
    }


def load_prf_cache(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"PRF cache not found:\n{path}"
        )

    with np.load(path, allow_pickle=False) as data:
        if "prf" not in data.files:
            raise KeyError(
                f"Missing 'prf' key in:\n{path}"
            )

        prf = np.asarray(
            data["prf"],
            dtype=np.float64,
        )

    if prf.ndim != 2:
        raise ValueError(
            "PRF must be a 2-D array, "
            f"got {prf.shape} in:\n{path}"
        )

    return prf


def validate_prediction_pair(pred_a: dict, pred_b: dict):
    probs_a = pred_a["probs"]
    probs_b = pred_b["probs"]

    hard_a = pred_a["predictions"]
    hard_b = pred_b["predictions"]

    labels_a = pred_a["labels"]
    labels_b = pred_b["labels"]

    if probs_a.shape != probs_b.shape:
        raise ValueError(
            "Probability shape mismatch: "
            f"{probs_a.shape} vs {probs_b.shape}"
        )

    if hard_a.shape != hard_b.shape:
        raise ValueError(
            "Hard prediction shape mismatch: "
            f"{hard_a.shape} vs {hard_b.shape}"
        )

    if labels_a.shape != labels_b.shape:
        raise ValueError(
            "Label shape mismatch: "
            f"{labels_a.shape} vs {labels_b.shape}"
        )

    if not np.array_equal(labels_a, labels_b):
        raise ValueError(
            "Ground-truth label ordering differs "
            "between the two prediction caches. "
            "The evaluation loaders must use the same sample order."
        )


def compute_accuracy_difference(
    accuracy_a: float,
    accuracy_b: float,
):
    return float(abs(accuracy_a - accuracy_b))


def compute_correctness_disagreement(
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    labels: np.ndarray,
):
    if predictions_a.shape != predictions_b.shape:
        raise ValueError("Prediction shape mismatch.")

    if predictions_a.shape != labels.shape:
        raise ValueError("Prediction / label shape mismatch.")

    correct_a = predictions_a == labels
    correct_b = predictions_b == labels

    return float(np.mean(correct_a != correct_b))


def compute_hard_prediction_disagreement(
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
):
    if predictions_a.shape != predictions_b.shape:
        raise ValueError("Prediction shape mismatch.")

    return float(np.mean(predictions_a != predictions_b))


def normalize_probability_rows(x: np.ndarray):
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, EPS, None)

    row_sums = np.sum(
        x,
        axis=1,
        keepdims=True,
    )

    if np.any(row_sums <= 0):
        raise ValueError("Probability row has non-positive total mass.")

    return x / row_sums


def compute_rowwise_js(
    p: np.ndarray,
    q: np.ndarray,
):
    if p.shape != q.shape:
        raise ValueError(
            "JSD input shape mismatch: "
            f"{p.shape} vs {q.shape}"
        )

    p = normalize_probability_rows(p)
    q = normalize_probability_rows(q)

    m = 0.5 * (p + q)

    kl_pm = np.sum(
        p * (np.log(p) - np.log(m)),
        axis=1,
    )

    kl_qm = np.sum(
        q * (np.log(q) - np.log(m)),
        axis=1,
    )

    return 0.5 * kl_pm + 0.5 * kl_qm


def build_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    num_classes: int,
):
    labels = np.asarray(labels).astype(np.int64, copy=False)
    predictions = np.asarray(predictions).astype(np.int64, copy=False)

    if labels.shape != predictions.shape:
        raise ValueError(
            "Label / prediction shape mismatch when building confusion matrix."
        )

    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(
            f"Ground-truth labels fall outside [0, {num_classes - 1}]."
        )

    if np.any(predictions < 0) or np.any(predictions >= num_classes):
        raise ValueError(
            f"Predictions fall outside [0, {num_classes - 1}]."
        )

    matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.float64,
    )

    np.add.at(
        matrix,
        (labels, predictions),
        1.0,
    )

    return matrix


def compute_confusion_js_divergence(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    num_classes: int,
):
    cm_a = build_confusion_matrix(
        labels=labels,
        predictions=predictions_a,
        num_classes=num_classes,
    )

    cm_b = build_confusion_matrix(
        labels=labels,
        predictions=predictions_b,
        num_classes=num_classes,
    )

    support = np.sum(cm_a, axis=1)
    valid_rows = support > 0

    if not np.any(valid_rows):
        raise ValueError(
            "No valid ground-truth classes found for confusion JSD."
        )

    js_per_class = compute_rowwise_js(
        cm_a[valid_rows],
        cm_b[valid_rows],
    )

    return float(np.mean(js_per_class))


def compute_js_divergence(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
):
    if probs_a.shape != probs_b.shape:
        raise ValueError("Probability shape mismatch.")

    js_values = compute_rowwise_js(
        probs_a,
        probs_b,
    )

    return float(np.mean(js_values))


def compute_cflc(
    prf_a: np.ndarray,
    prf_b: np.ndarray,
):
    if prf_a.shape != prf_b.shape:
        raise ValueError(
            "PRF shape mismatch: "
            f"{prf_a.shape} vs {prf_b.shape}"
        )

    cos_values = cosine_similarity_batch(
        prf_a,
        prf_b,
    )

    return float(np.mean(cos_values))


def analyze_pair(row):
    dataset = str(row["dataset"])
    architecture = str(row["architecture"])

    pred_path_a = Path(str(row["prediction_path_A"]))
    pred_path_b = Path(str(row["prediction_path_B"]))
    prf_path_a = Path(str(row["prf_path_A"]))
    prf_path_b = Path(str(row["prf_path_B"]))

    pred_a = load_prediction_cache(pred_path_a)
    pred_b = load_prediction_cache(pred_path_b)

    validate_prediction_pair(pred_a, pred_b)

    prf_a = load_prf_cache(prf_path_a)
    prf_b = load_prf_cache(prf_path_b)

    if prf_a.shape[0] != pred_a["probs"].shape[0]:
        raise ValueError(
            "PRF / prediction sample-count mismatch for model A: "
            f"{prf_a.shape[0]} vs {pred_a['probs'].shape[0]}"
        )

    if prf_b.shape[0] != pred_b["probs"].shape[0]:
        raise ValueError(
            "PRF / prediction sample-count mismatch for model B: "
            f"{prf_b.shape[0]} vs {pred_b['probs'].shape[0]}"
        )

    if prf_a.shape[1] != pred_a["probs"].shape[1]:
        raise ValueError(
            "PRF / probability class-dimension mismatch for model A: "
            f"{prf_a.shape[1]} vs {pred_a['probs'].shape[1]}"
        )

    if prf_b.shape[1] != pred_b["probs"].shape[1]:
        raise ValueError(
            "PRF / probability class-dimension mismatch for model B: "
            f"{prf_b.shape[1]} vs {pred_b['probs'].shape[1]}"
        )

    accuracy_a = pred_a["accuracy"]
    accuracy_b = pred_b["accuracy"]

    accuracy_difference = compute_accuracy_difference(
        accuracy_a,
        accuracy_b,
    )

    correctness_disagreement = compute_correctness_disagreement(
        pred_a["predictions"],
        pred_b["predictions"],
        pred_a["labels"],
    )

    hard_disagreement = compute_hard_prediction_disagreement(
        pred_a["predictions"],
        pred_b["predictions"],
    )

    num_classes = pred_a["probs"].shape[1]

    confusion_js_divergence = compute_confusion_js_divergence(
        labels=pred_a["labels"],
        predictions_a=pred_a["predictions"],
        predictions_b=pred_b["predictions"],
        num_classes=num_classes,
    )

    js_divergence = compute_js_divergence(
        pred_a["probs"],
        pred_b["probs"],
    )

    cflc = compute_cflc(prf_a, prf_b)

    return {
        "pair_id": row["pair_id"],
        "dataset": dataset,
        "architecture": architecture,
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
        "hard_prediction_disagreement": hard_disagreement,
        "confusion_js_divergence": confusion_js_divergence,
        "js_divergence": js_divergence,
        "CFLC": cflc,
        "prediction_path_A": str(pred_path_a),
        "prediction_path_B": str(pred_path_b),
        "prf_path_A": str(prf_path_a),
        "prf_path_B": str(prf_path_b),
    }


def save_results(result_records, failed_pairs):
    if not result_records:
        return

    result_df = pd.DataFrame(
        result_records,
        columns=OUTPUT_COLUMNS,
    )

    SAVE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with pd.ExcelWriter(
        SAVE_PATH,
        engine="openpyxl",
    ) as writer:
        result_df.to_excel(
            writer,
            sheet_name="pair_results",
            index=False,
        )

        if failed_pairs:
            pd.DataFrame(failed_pairs).to_excel(
                writer,
                sheet_name="failed_pairs",
                index=False,
            )


def validate_inputs():
    if not PAIR_PATH.exists():
        raise FileNotFoundError(
            f"Pair manifest not found:\n{PAIR_PATH}\n\n"
            "Run experiments/rq2_function_pair_generator_fixed.py first."
        )


def main():
    print()
    print("=" * 76)
    print("RQ2 FUNCTION ANALYSIS - FIVE FUNCTIONAL METRICS")
    print("=" * 76)

    validate_inputs()

    print(f"Loading pair manifest:\n{PAIR_PATH}")

    pair_df = pd.read_csv(PAIR_PATH)

    print(f"Found {len(pair_df)} pairs.")

    result_records = []
    failed_pairs = []

    architecture_groups = list(
        pair_df.groupby(
            ["dataset", "architecture"],
            sort=False,
        )
    )

    print(
        f"Found {len(architecture_groups)} "
        "dataset / architecture groups."
    )

    for group_index, (group_key, group_df) in enumerate(
        architecture_groups,
        start=1,
    ):
        dataset, architecture = group_key

        print()
        print("=" * 76)
        print(
            f"GROUP {group_index}/{len(architecture_groups)}"
        )
        print(f"Dataset      : {dataset}")
        print(f"Architecture : {architecture}")
        print(f"Pairs        : {len(group_df)}")
        print("=" * 76)

        group_success = 0
        group_failed = 0

        for local_index, (_, row) in enumerate(
            group_df.iterrows(),
            start=1,
        ):
            print()
            print("-" * 76)
            print(
                f"PAIR {local_index}/{len(group_df)} "
                "in current architecture"
            )
            print(f"ID: {row['pair_id']}")

            try:
                result = analyze_pair(row)
                result_records.append(result)
                group_success += 1

                print(
                    "Accuracy diff        : "
                    f"{result['accuracy_difference']:.6f}"
                )
                print(
                    "Correctness disagree : "
                    f"{result['correctness_disagreement']:.6f}"
                )
                print(
                    "Hard disagree        : "
                    f"{result['hard_prediction_disagreement']:.6f}"
                )
                print(
                    "Confusion JS         : "
                    f"{result['confusion_js_divergence']:.6f}"
                )
                print(
                    "Sample-wise JS       : "
                    f"{result['js_divergence']:.6f}"
                )
                print(
                    "CFLC                 : "
                    f"{result['CFLC']:.6f}"
                )

            except Exception as e:
                print(
                    f"[ERROR] {type(e).__name__}: {e}"
                )

                group_failed += 1
                failed_pairs.append(
                    {
                        "pair_id": row["pair_id"],
                        "dataset": dataset,
                        "architecture": architecture,
                        "error_type": type(e).__name__,
                        "error_message": str(e),
                    }
                )

        save_results(
            result_records=result_records,
            failed_pairs=failed_pairs,
        )

        print()
        print("[ARCHITECTURE SAVED]")
        print(
            f"Successful pairs in group : {group_success}"
        )
        print(
            f"Failed pairs in group     : {group_failed}"
        )
        print(
            f"Current total success     : {len(result_records)}"
        )
        print(
            f"Current total failed      : {len(failed_pairs)}"
        )
        print(f"Saved to                  : {SAVE_PATH}")

    if not result_records:
        raise RuntimeError(
            "No pair was analyzed successfully."
        )

    save_results(
        result_records=result_records,
        failed_pairs=failed_pairs,
    )

    print()
    print("=" * 76)
    print("RQ2 FUNCTION ANALYSIS FINISHED")
    print("=" * 76)
    print(f"Successful pairs : {len(result_records)}")
    print(f"Failed pairs     : {len(failed_pairs)}")
    print(f"Saved to         : {SAVE_PATH}")

    print()
    print("Functional measures:")
    print("  1. accuracy_difference")
    print("  2. correctness_disagreement")
    print("  3. hard_prediction_disagreement")
    print("  4. confusion_js_divergence")
    print("  5. js_divergence")
    print("  6. CFLC (PRF similarity)")

    print()
    print("Output columns:")
    for column in OUTPUT_COLUMNS:
        print(f"  - {column}")

    print("=" * 76)


if __name__ == "__main__":
    main()
