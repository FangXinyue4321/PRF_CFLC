"""
RQ3 NLP Extended Functional Analysis

Purpose
-------
Analyze every model pair listed in:

    <workspace>/rq3/function_extended_pairs.csv

This is the RQ3 extension of the original RQ2 functional analysis.

For each SAME-DATASET model pair, the script computes:

    1. Accuracy Difference
    2. Correctness Disagreement
    3. Hard Prediction Disagreement
    4. Confusion-Matrix Jensen-Shannon Divergence
    5. Sample-wise Softmax Jensen-Shannon Divergence
    6. CFLC (PRF cosine similarity)

The first five quantities are functional/behavioral measures.
CFLC is the PRF-based model similarity measure.

Important
---------
- Cross-architecture pairs ARE supported.
- Cross-dataset pairs are NOT expected.
- No model inference is performed here.
- Existing prediction caches and PRF caches are reused.
- Results are saved incrementally after each dataset.

Output
------
    <workspace>/rq3/function_extended_results.xlsx

Sheets:
    pair_results
    failed_pairs      (only if failures occur)
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.similarity import cosine_similarity_batch


# ==========================================================
# 1. Paths
# ==========================================================

PAIR_PATH = Path(
    legacy_path('rq3/function_extended_pairs.csv')
)

SAVE_PATH = Path(
    legacy_path('rq3/function_extended_results_nlp.xlsx')
)

EPS = 1e-12


# ==========================================================
# 2. Output columns
# ==========================================================

OUTPUT_COLUMNS = [
    "pair_id",

    "dataset",

    "architecture_A",
    "architecture_B",

    "model_A",
    "model_B",

    "augmentation_A",
    "augmentation_B",

    "checkpoint_A",
    "checkpoint_B",

    "same_architecture",
    "same_augmentation",

    "architecture_relation",
    "augmentation_relation",

    "pair_type",

    # ------------------------------------------------------
    # Functional measures
    # ------------------------------------------------------
    "accuracy_A",
    "accuracy_B",
    "accuracy_difference",

    "correctness_disagreement",

    "hard_prediction_disagreement",

    "confusion_js_divergence",

    "js_divergence",

    # ------------------------------------------------------
    # PRF similarity
    # ------------------------------------------------------
    "CFLC",

    # ------------------------------------------------------
    # Paths
    # ------------------------------------------------------
    "model_path_A",
    "model_path_B",

    "prediction_path_A",
    "prediction_path_B",

    "prf_path_A",
    "prf_path_B",
]


# ==========================================================
# 3. Cache loading
# ==========================================================

def load_prediction_cache(
    path: Path,
):
    """
    Load one prediction cache.

    Required keys:
        probs
        predictions
        labels
        accuracy
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction cache not found:\n{path}"
        )

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        required = {
            "probs",
            "predictions",
            "labels",
            "accuracy",
        }

        missing = (
            required
            - set(data.files)
        )

        if missing:
            raise KeyError(
                "Missing prediction-cache keys "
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
            "Prediction probabilities must be a "
            f"2-D array, got {probs.shape} in:\n{path}"
        )

    if len(predictions) != probs.shape[0]:
        raise ValueError(
            "Prediction-count / probability-count "
            f"mismatch in:\n{path}"
        )

    if len(labels) != probs.shape[0]:
        raise ValueError(
            "Label-count / probability-count "
            f"mismatch in:\n{path}"
        )

    # Hard predictions must agree with the probability argmax.
    argmax_predictions = np.argmax(probs, axis=1)
    if not np.array_equal(predictions, argmax_predictions):
        raise ValueError(
            "Cached hard predictions do not match argmax(probs) in:\n"
            f"{path}"
        )

    # Recompute accuracy from the exact cached label ordering.
    recomputed_accuracy = float(np.mean(predictions == labels))
    if not np.isclose(accuracy, recomputed_accuracy, atol=1e-8, rtol=1e-7):
        raise ValueError(
            "Cached accuracy does not match predictions/labels in:\n"
            f"{path}\n"
            f"cached={accuracy}, recomputed={recomputed_accuracy}"
        )

    return {
        "probs": probs,
        "predictions": predictions,
        "labels": labels,
        "accuracy": accuracy,
    }


def load_prf_cache(
    path: Path,
):
    """
    Load one PRF cache.

    Required key:
        prf
    """

    if not path.exists():
        raise FileNotFoundError(
            f"PRF cache not found:\n{path}"
        )

    with np.load(
        path,
        allow_pickle=False,
    ) as data:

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


# ==========================================================
# 4. Prediction-pair validation
# ==========================================================

def validate_prediction_pair(
    pred_a: dict,
    pred_b: dict,
):
    """
    Ensure that two prediction caches are directly comparable.

    For a valid pair:
        - same number of samples
        - same number of output classes
        - same hard-prediction shape
        - same label shape
        - identical ground-truth label ordering
    """

    probs_a = pred_a["probs"]
    probs_b = pred_b["probs"]

    hard_a = pred_a["predictions"]
    hard_b = pred_b["predictions"]

    labels_a = pred_a["labels"]
    labels_b = pred_b["labels"]

    if probs_a.shape != probs_b.shape:
        raise ValueError(
            "Probability shape mismatch: "
            f"{probs_a.shape} vs "
            f"{probs_b.shape}"
        )

    if hard_a.shape != hard_b.shape:
        raise ValueError(
            "Hard prediction shape mismatch: "
            f"{hard_a.shape} vs "
            f"{hard_b.shape}"
        )

    if labels_a.shape != labels_b.shape:
        raise ValueError(
            "Label shape mismatch: "
            f"{labels_a.shape} vs "
            f"{labels_b.shape}"
        )

    if not np.array_equal(
        labels_a,
        labels_b,
    ):
        raise ValueError(
            "Ground-truth label ordering differs "
            "between the two prediction caches. "
            "The evaluation loaders must use the "
            "same sample ordering."
        )


# ==========================================================
# 5. Functional measure 1:
#    Accuracy Difference
# ==========================================================

def compute_accuracy_difference(
    accuracy_a: float,
    accuracy_b: float,
):
    """
    Absolute difference in dataset-level accuracy.
    """

    return float(
        abs(
            accuracy_a
            - accuracy_b
        )
    )


# ==========================================================
# 6. Functional measure 2:
#    Correctness Disagreement
# ==========================================================

def compute_correctness_disagreement(
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    labels: np.ndarray,
):
    """
    Compare whether the two models are correct on the same samples.

    For sample i:

        correct_A(i) = [pred_A(i) == y_i]
        correct_B(i) = [pred_B(i) == y_i]

    Correctness disagreement is the fraction of samples on which
    one model is correct and the other is wrong.

    Note
    ----
    This differs from hard prediction disagreement.

    Example:
        true label = cat
        model A    = dog
        model B    = car

    Both models are wrong:
        correctness disagreement = 0

    But their predicted classes differ:
        hard prediction disagreement = 1
    """

    if (
        predictions_a.shape
        != predictions_b.shape
    ):
        raise ValueError(
            "Prediction shape mismatch."
        )

    if (
        predictions_a.shape
        != labels.shape
    ):
        raise ValueError(
            "Prediction / label shape mismatch."
        )

    correct_a = (
        predictions_a
        == labels
    )

    correct_b = (
        predictions_b
        == labels
    )

    disagreement = np.mean(
        correct_a
        != correct_b
    )

    return float(
        disagreement
    )


# ==========================================================
# 7. Functional measure 3:
#    Hard Prediction Disagreement
# ==========================================================

def compute_hard_prediction_disagreement(
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
):
    """
    Fraction of samples for which the two models predict
    different hard class labels.
    """

    if (
        predictions_a.shape
        != predictions_b.shape
    ):
        raise ValueError(
            "Prediction shape mismatch."
        )

    disagreement = np.mean(
        predictions_a
        != predictions_b
    )

    return float(
        disagreement
    )


# ==========================================================
# 8. Shared Jensen-Shannon utilities
# ==========================================================

def normalize_probability_rows(
    x: np.ndarray,
):
    """
    Clip and row-normalize a probability-like matrix.
    """

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    x = np.clip(
        x,
        EPS,
        None,
    )

    row_sums = np.sum(
        x,
        axis=1,
        keepdims=True,
    )

    return (
        x
        / row_sums
    )


def compute_rowwise_js(
    p: np.ndarray,
    q: np.ndarray,
):
    """
    Compute Jensen-Shannon divergence independently for
    every row of p and q.

    Natural logarithms are used, so JSD is measured in nats.

    Returns
    -------
    np.ndarray
        One JSD value per row.
    """

    if p.shape != q.shape:
        raise ValueError(
            "JSD input shape mismatch: "
            f"{p.shape} vs {q.shape}"
        )

    p = normalize_probability_rows(
        p
    )

    q = normalize_probability_rows(
        q
    )

    m = (
        0.5
        * (
            p
            + q
        )
    )

    kl_pm = np.sum(
        p
        * (
            np.log(p)
            - np.log(m)
        ),
        axis=1,
    )

    kl_qm = np.sum(
        q
        * (
            np.log(q)
            - np.log(m)
        ),
        axis=1,
    )

    js_values = (
        0.5
        * kl_pm
        + 0.5
        * kl_qm
    )

    return js_values


# ==========================================================
# 9. Functional measure 4:
#    Confusion-Matrix JSD
# ==========================================================

def build_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    num_classes: int,
):
    """
    Construct a C x C confusion-count matrix.

    Rows:
        ground-truth classes

    Columns:
        predicted classes
    """

    labels = np.asarray(
        labels
    ).astype(
        np.int64,
        copy=False,
    )

    predictions = np.asarray(
        predictions
    ).astype(
        np.int64,
        copy=False,
    )

    if labels.shape != predictions.shape:
        raise ValueError(
            "Label / prediction shape mismatch "
            "when building confusion matrix."
        )

    if np.any(
        labels < 0
    ) or np.any(
        labels >= num_classes
    ):
        raise ValueError(
            "Ground-truth labels fall outside "
            f"[0, {num_classes - 1}]."
        )

    if np.any(
        predictions < 0
    ) or np.any(
        predictions >= num_classes
    ):
        raise ValueError(
            "Predictions fall outside "
            f"[0, {num_classes - 1}]."
        )

    matrix = np.zeros(
        (
            num_classes,
            num_classes,
        ),
        dtype=np.float64,
    )

    np.add.at(
        matrix,
        (
            labels,
            predictions,
        ),
        1.0,
    )

    return matrix


def compute_confusion_js_divergence(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    num_classes: int,
):
    """
    Compare class-conditional confusion behavior.

    Procedure
    ---------
    1. Build one C x C confusion matrix per model.
    2. For each ground-truth class c, normalize row c into a
       probability distribution over predicted classes.
    3. Compute JSD between the two class-conditional prediction
       distributions.
    4. Average JSD equally across ground-truth classes that are
       present in the evaluation set.

    Interpretation
    --------------
    Low value:
        the two models make similar class-level confusions.

    High value:
        their class-level error/prediction structures differ.

    This measure is deliberately more structured than accuracy,
    but coarser than sample-wise softmax JSD.
    """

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

    support = np.sum(
        cm_a,
        axis=1,
    )

    valid_rows = (
        support > 0
    )

    if not np.any(
        valid_rows
    ):
        raise ValueError(
            "No valid ground-truth classes found "
            "for confusion JSD."
        )

    p = cm_a[
        valid_rows
    ]

    q = cm_b[
        valid_rows
    ]

    js_per_class = compute_rowwise_js(
        p,
        q,
    )

    return float(
        np.mean(
            js_per_class
        )
    )


# ==========================================================
# 10. Functional measure 5:
#     Sample-wise Softmax JSD
# ==========================================================

def compute_js_divergence(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
):
    """
    Compute JSD between the two softmax distributions for
    each sample, then average over samples.
    """

    if probs_a.shape != probs_b.shape:
        raise ValueError(
            "Probability shape mismatch."
        )

    js_values = compute_rowwise_js(
        probs_a,
        probs_b,
    )

    return float(
        np.mean(
            js_values
        )
    )


# ==========================================================
# 11. PRF similarity:
#     CFLC
# ==========================================================

def compute_cflc(
    prf_a: np.ndarray,
    prf_b: np.ndarray,
):
    """
    Preserve the same CFLC definition used in the original
    RQ2 analysis:

        cosine similarity between same-sample PRF vectors,
        averaged over samples.
    """

    if prf_a.shape != prf_b.shape:
        raise ValueError(
            "PRF shape mismatch: "
            f"{prf_a.shape} vs "
            f"{prf_b.shape}"
        )

    cos_values = (
        cosine_similarity_batch(
            prf_a,
            prf_b,
        )
    )

    return float(
        np.mean(
            cos_values
        )
    )


# ==========================================================
# 12. Analyze one pair
# ==========================================================

def analyze_pair(
    row,
    prediction_cache: dict,
    prf_cache: dict,
):
    """
    Analyze one pair.

    prediction_cache and prf_cache are in-memory dictionaries
    used within the current dataset so that the same model file
    is not repeatedly loaded for every pair.
    """

    dataset = str(
        row["dataset"]
    )

    pred_path_a = Path(
        str(
            row[
                "prediction_path_A"
            ]
        )
    )

    pred_path_b = Path(
        str(
            row[
                "prediction_path_B"
            ]
        )
    )

    prf_path_a = Path(
        str(
            row[
                "prf_path_A"
            ]
        )
    )

    prf_path_b = Path(
        str(
            row[
                "prf_path_B"
            ]
        )
    )

    # ------------------------------------------------------
    # NLP cache identity validation.
    #
    # Historical NLP cache metadata may contain descriptive
    # values such as augmentation="none", so the pair manifest
    # plus canonical cache path are the source of truth.
    # ------------------------------------------------------
    architecture_a = str(row["architecture_A"])
    architecture_b = str(row["architecture_B"])
    augmentation_a = str(row["augmentation_A"])
    augmentation_b = str(row["augmentation_B"])

    for side, architecture, augmentation, pred_path, prf_path in [
        ("A", architecture_a, augmentation_a, pred_path_a, prf_path_a),
        ("B", architecture_b, augmentation_b, pred_path_b, prf_path_b),
    ]:
        for kind, cache_path in [
            ("prediction", pred_path),
            ("PRF", prf_path),
        ]:
            parts = set(cache_path.parts)

            if dataset not in parts:
                raise ValueError(
                    f"{side} {kind} path does not contain dataset "
                    f"{dataset}: {cache_path}"
                )

            if architecture not in parts:
                raise ValueError(
                    f"{side} {kind} path does not contain architecture "
                    f"{architecture}: {cache_path}"
                )

            if augmentation in {"aug1", "aug2"} and augmentation not in parts:
                raise ValueError(
                    f"{side} {kind} path does not contain augmentation "
                    f"{augmentation}: {cache_path}"
                )

    # ------------------------------------------------------
    # Load prediction caches, reusing memory when possible
    # ------------------------------------------------------

    pred_key_a = str(
        pred_path_a
    )

    pred_key_b = str(
        pred_path_b
    )

    if (
        pred_key_a
        not in prediction_cache
    ):
        prediction_cache[
            pred_key_a
        ] = load_prediction_cache(
            pred_path_a
        )

    if (
        pred_key_b
        not in prediction_cache
    ):
        prediction_cache[
            pred_key_b
        ] = load_prediction_cache(
            pred_path_b
        )

    pred_a = prediction_cache[
        pred_key_a
    ]

    pred_b = prediction_cache[
        pred_key_b
    ]

    validate_prediction_pair(
        pred_a,
        pred_b,
    )

    expected_classes = {
        "agnews": 4,
        "mnli": 3,
    }

    if dataset not in expected_classes:
        raise ValueError(
            f"Unexpected NLP dataset in RQ3 manifest: {dataset}"
        )

    observed_classes = pred_a["probs"].shape[1]
    if observed_classes != expected_classes[dataset]:
        raise ValueError(
            f"Unexpected class dimension for {dataset}: "
            f"{observed_classes} != {expected_classes[dataset]}"
        )

    # ------------------------------------------------------
    # Load PRF caches, reusing memory when possible
    # ------------------------------------------------------

    prf_key_a = str(
        prf_path_a
    )

    prf_key_b = str(
        prf_path_b
    )

    if (
        prf_key_a
        not in prf_cache
    ):
        prf_cache[
            prf_key_a
        ] = load_prf_cache(
            prf_path_a
        )

    if (
        prf_key_b
        not in prf_cache
    ):
        prf_cache[
            prf_key_b
        ] = load_prf_cache(
            prf_path_b
        )

    prf_a = prf_cache[
        prf_key_a
    ]

    prf_b = prf_cache[
        prf_key_b
    ]

    # ------------------------------------------------------
    # PRF / prediction consistency
    # ------------------------------------------------------

    if (
        prf_a.shape[0]
        != pred_a["probs"].shape[0]
    ):
        raise ValueError(
            "PRF / prediction sample-count "
            "mismatch for model A: "
            f"{prf_a.shape[0]} vs "
            f"{pred_a['probs'].shape[0]}"
        )

    if (
        prf_b.shape[0]
        != pred_b["probs"].shape[0]
    ):
        raise ValueError(
            "PRF / prediction sample-count "
            "mismatch for model B: "
            f"{prf_b.shape[0]} vs "
            f"{pred_b['probs'].shape[0]}"
        )

    # PRF output dimension should match the prediction
    # probability dimension for each model.
    if (
        prf_a.shape[1]
        != pred_a["probs"].shape[1]
    ):
        raise ValueError(
            "PRF / probability class-dimension "
            "mismatch for model A: "
            f"{prf_a.shape[1]} vs "
            f"{pred_a['probs'].shape[1]}"
        )

    if (
        prf_b.shape[1]
        != pred_b["probs"].shape[1]
    ):
        raise ValueError(
            "PRF / probability class-dimension "
            "mismatch for model B: "
            f"{prf_b.shape[1]} vs "
            f"{pred_b['probs'].shape[1]}"
        )

    # ------------------------------------------------------
    # Compute metrics
    # ------------------------------------------------------

    accuracy_a = (
        pred_a["accuracy"]
    )

    accuracy_b = (
        pred_b["accuracy"]
    )

    accuracy_difference = (
        compute_accuracy_difference(
            accuracy_a,
            accuracy_b,
        )
    )

    correctness_disagreement = (
        compute_correctness_disagreement(
            pred_a["predictions"],
            pred_b["predictions"],
            pred_a["labels"],
        )
    )

    hard_disagreement = (
        compute_hard_prediction_disagreement(
            pred_a["predictions"],
            pred_b["predictions"],
        )
    )

    num_classes = (
        pred_a["probs"].shape[1]
    )

    confusion_js_divergence = (
        compute_confusion_js_divergence(
            labels=pred_a["labels"],
            predictions_a=pred_a[
                "predictions"
            ],
            predictions_b=pred_b[
                "predictions"
            ],
            num_classes=num_classes,
        )
    )

    js_divergence = (
        compute_js_divergence(
            pred_a["probs"],
            pred_b["probs"],
        )
    )

    cflc = compute_cflc(
        prf_a,
        prf_b,
    )

    return {
        "pair_id":
            row["pair_id"],

        "dataset":
            dataset,

        "architecture_A":
            row["architecture_A"],

        "architecture_B":
            row["architecture_B"],

        "model_A":
            row["model_A"],

        "model_B":
            row["model_B"],

        "augmentation_A":
            row["augmentation_A"],

        "augmentation_B":
            row["augmentation_B"],

        "checkpoint_A":
            row["checkpoint_A"],

        "checkpoint_B":
            row["checkpoint_B"],

        "same_architecture":
            row["same_architecture"],

        "same_augmentation":
            row["same_augmentation"],

        "architecture_relation":
            row["architecture_relation"],

        "augmentation_relation":
            row["augmentation_relation"],

        "pair_type":
            row["pair_type"],

        "accuracy_A":
            accuracy_a,

        "accuracy_B":
            accuracy_b,

        "accuracy_difference":
            accuracy_difference,

        "correctness_disagreement":
            correctness_disagreement,

        "hard_prediction_disagreement":
            hard_disagreement,

        "confusion_js_divergence":
            confusion_js_divergence,

        "js_divergence":
            js_divergence,

        "CFLC":
            cflc,

        "model_path_A":
            str(
                row["model_path_A"]
            ),

        "model_path_B":
            str(
                row["model_path_B"]
            ),

        "prediction_path_A":
            str(
                pred_path_a
            ),

        "prediction_path_B":
            str(
                pred_path_b
            ),

        "prf_path_A":
            str(
                prf_path_a
            ),

        "prf_path_B":
            str(
                prf_path_b
            ),
    }


# ==========================================================
# 13. Save results
# ==========================================================

def save_results(
    result_records,
    failed_pairs,
):
    """
    Overwrite the Excel workbook with the current cumulative
    results.

    This is called after every dataset, so partial progress
    survives if a later dataset fails.
    """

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

            failed_df = pd.DataFrame(
                failed_pairs
            )

            failed_df.to_excel(
                writer,
                sheet_name="failed_pairs",
                index=False,
            )


# ==========================================================
# 14. Input validation
# ==========================================================

def validate_inputs():

    if not PAIR_PATH.exists():
        raise FileNotFoundError(
            f"Extended pair manifest not found:\n"
            f"{PAIR_PATH}\n\n"
            "Run "
            "experiments/"
            "rq3_nlp_function_extended_pair_generator.py "
            "first."
        )


def validate_pair_manifest(
    pair_df: pd.DataFrame,
):
    """
    Ensure the new RQ3 pair table contains every column
    required by this analysis.
    """

    required_columns = {
        "pair_id",
        "dataset",

        "architecture_A",
        "architecture_B",

        "model_A",
        "model_B",

        "augmentation_A",
        "augmentation_B",

        "checkpoint_A",
        "checkpoint_B",

        "same_architecture",
        "same_augmentation",

        "architecture_relation",
        "augmentation_relation",

        "pair_type",

        "model_path_A",
        "model_path_B",

        "prediction_path_A",
        "prediction_path_B",

        "prf_path_A",
        "prf_path_B",
    }

    missing = (
        required_columns
        - set(
            pair_df.columns
        )
    )

    if missing:
        raise KeyError(
            "Extended pair manifest is missing "
            f"columns: {sorted(missing)}"
        )

    if (
        pair_df[
            "pair_id"
        ].duplicated().any()
    ):
        duplicates = (
            pair_df.loc[
                pair_df[
                    "pair_id"
                ].duplicated(),
                "pair_id",
            ]
            .tolist()
        )

        raise ValueError(
            "Duplicate pair IDs in manifest: "
            f"{duplicates}"
        )


# ==========================================================
# 15. Main
# ==========================================================

def main():

    print()
    print("=" * 76)
    print(
        "RQ3 NLP EXTENDED FUNCTION ANALYSIS"
    )
    print("=" * 76)

    validate_inputs()

    print(
        "Loading extended pair manifest:"
    )

    print(
        f"  {PAIR_PATH}"
    )

    pair_df = pd.read_csv(
        PAIR_PATH
    )

    validate_pair_manifest(
        pair_df
    )

    print(
        f"Found {len(pair_df)} pairs."
    )

    dataset_groups = list(
        pair_df.groupby(
            "dataset",
            sort=False,
        )
    )

    print(
        f"Found {len(dataset_groups)} "
        f"dataset groups."
    )

    result_records = []
    failed_pairs = []

    # ======================================================
    # Process dataset by dataset
    # ======================================================

    for dataset_index, (
        dataset,
        dataset_df,
    ) in enumerate(
        dataset_groups,
        start=1,
    ):

        print()
        print("=" * 76)

        print(
            f"DATASET "
            f"{dataset_index}/"
            f"{len(dataset_groups)}"
        )

        print(
            f"Dataset : {dataset}"
        )

        print(
            f"Pairs   : {len(dataset_df)}"
        )

        print("=" * 76)

        # --------------------------------------------------
        # In-memory cache is scoped to ONE dataset.
        #
        # This avoids repeatedly loading the same model for
        # hundreds of pairs, while preventing all datasets'
        # PRFs from accumulating in RAM at once.
        # --------------------------------------------------

        prediction_cache = {}
        prf_cache = {}

        dataset_success = 0
        dataset_failed = 0

        for local_index, (
            _,
            row,
        ) in enumerate(
            dataset_df.iterrows(),
            start=1,
        ):

            print()
            print("-" * 76)

            print(
                f"PAIR "
                f"{local_index}/"
                f"{len(dataset_df)} "
                f"in {dataset}"
            )

            print(
                f"ID: "
                f"{row['pair_id']}"
            )

            print(
                "Architectures: "
                f"{row['architecture_A']} "
                f"vs "
                f"{row['architecture_B']}"
            )

            print(
                "Relationship : "
                f"{row['pair_type']}"
            )

            try:

                result = analyze_pair(
                    row=row,
                    prediction_cache=
                        prediction_cache,
                    prf_cache=
                        prf_cache,
                )

                result_records.append(
                    result
                )

                dataset_success += 1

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
                    f"[ERROR] "
                    f"{type(e).__name__}: "
                    f"{e}"
                )

                dataset_failed += 1

                failed_pairs.append(
                    {
                        "pair_id":
                            row["pair_id"],

                        "dataset":
                            dataset,

                        "architecture_A":
                            row[
                                "architecture_A"
                            ],

                        "architecture_B":
                            row[
                                "architecture_B"
                            ],

                        "pair_type":
                            row["pair_type"],

                        "error_type":
                            type(e).__name__,

                        "error_message":
                            str(e),
                    }
                )

        # --------------------------------------------------
        # Save after each dataset
        # --------------------------------------------------

        save_results(
            result_records=
                result_records,
            failed_pairs=
                failed_pairs,
        )

        print()
        print(
            "[DATASET SAVED]"
        )

        print(
            f"Successful pairs in dataset : "
            f"{dataset_success}"
        )

        print(
            f"Failed pairs in dataset     : "
            f"{dataset_failed}"
        )

        print(
            f"Current total success       : "
            f"{len(result_records)}"
        )

        print(
            f"Current total failed        : "
            f"{len(failed_pairs)}"
        )

        print(
            f"Prediction caches loaded    : "
            f"{len(prediction_cache)}"
        )

        print(
            f"PRF caches loaded           : "
            f"{len(prf_cache)}"
        )

        print(
            f"Saved to                    : "
            f"{SAVE_PATH}"
        )

        # Explicitly release dataset caches before moving
        # to the next dataset.
        prediction_cache.clear()
        prf_cache.clear()

    # ======================================================
    # Final checks and save
    # ======================================================

    if not result_records:
        raise RuntimeError(
            "No pair was analyzed successfully."
        )

    save_results(
        result_records=
            result_records,
        failed_pairs=
            failed_pairs,
    )

    print()
    print("=" * 76)
    print(
        "RQ3 NLP EXTENDED FUNCTION ANALYSIS FINISHED"
    )
    print("=" * 76)

    print(
        f"Successful pairs : "
        f"{len(result_records)}"
    )

    print(
        f"Failed pairs     : "
        f"{len(failed_pairs)}"
    )

    print(
        f"Saved to         : "
        f"{SAVE_PATH}"
    )

    print()
    print(
        "Functional measures:"
    )

    print(
        "  1. accuracy_difference"
    )

    print(
        "  2. correctness_disagreement"
    )

    print(
        "  3. hard_prediction_disagreement"
    )

    print(
        "  4. confusion_js_divergence"
    )

    print(
        "  5. js_divergence"
    )

    print()
    print(
        "PRF measure:"
    )

    print(
        "  6. CFLC"
    )

    print()
    print(
        "Output columns:"
    )

    for column in OUTPUT_COLUMNS:

        print(
            f"  - {column}"
        )

    print("=" * 76)


# ==========================================================
# Entry
# ==========================================================

if __name__ == "__main__":
    main()
