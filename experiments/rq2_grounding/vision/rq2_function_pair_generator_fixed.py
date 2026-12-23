"""
RQ2 Function Pair Generator

Design
------
The config file remains the ONLY source of experiment scope:
    - which datasets participate
    - which architectures participate
    - which augmentations are expected
    - which model IDs are expected
    - which checkpoint name is expected

The actual filesystem decides which configured models really exist.

For each configured dataset / architecture:
    1. Check every configured:
           augmentation / model_id / checkpoint.pth
    2. Keep only checkpoints that actually exist.
    3. Generate every unordered pair among the existing models.
    4. Classify pairs as:
           within_aug
           between_aug
    5. Save direct cache paths for:
           saved_predictions/.../*_predictions.npz
           saved_prfs/.../*_prf.npz

Missing model checkpoints are reported and skipped.
They do NOT cause the script to fail.

Example
-------
If only these models exist:

    aug1/model1/final.pth
    aug1/model2/final.pth
    aug1/model3/final.pth

and aug2 is absent, the script generates exactly:

    model1 - model2
    model1 - model3
    model2 - model3

=> 3 within_aug pairs.
"""
from project_paths import legacy_path, input_root, runtime_root

from itertools import combinations
from pathlib import Path

import pandas as pd

from configs.rq2_function_config import (
    FUNCTION_EXPERIMENTS,
    AUGMENTATIONS,
    MODEL_IDS,
    CHECKPOINT,
)


# ==========================================================
# 1. Global paths
# ==========================================================

MODEL_ROOT = Path(
    legacy_path('saved_models')
)

PREDICTION_ROOT = Path(
    legacy_path('saved_predictions')
)

PRF_ROOT = Path(
    legacy_path('saved_prfs')
)

SAVE_ROOT = Path(
    legacy_path('rq2')
)

PAIR_SAVE_PATH = (
    SAVE_ROOT
    / "function_pairs.csv"
)


# ==========================================================
# 2. Output columns
# ==========================================================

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

    # Original checkpoint paths
    "model_path_A",
    "model_path_B",

    # Prediction-cache paths
    "prediction_path_A",
    "prediction_path_B",

    # PRF-cache paths
    "prf_path_A",
    "prf_path_B",
]


# ==========================================================
# 3. Validate configuration
# ==========================================================

def validate_config():
    """
    Validate only the experiment-design configuration.

    Missing model files are NOT config errors.
    They are handled later by filesystem discovery.
    """

    if not FUNCTION_EXPERIMENTS:
        raise ValueError(
            "FUNCTION_EXPERIMENTS is empty."
        )

    if not AUGMENTATIONS:
        raise ValueError(
            "AUGMENTATIONS is empty."
        )

    if len(MODEL_IDS) < 2:
        raise ValueError(
            "At least two MODEL_IDS are required."
        )

    if not CHECKPOINT:
        raise ValueError(
            "CHECKPOINT must not be empty."
        )

    seen = set()

    for experiment in FUNCTION_EXPERIMENTS:

        if "dataset" not in experiment:
            raise KeyError(
                "Missing 'dataset' in "
                f"experiment: {experiment}"
            )

        if "architecture" not in experiment:
            raise KeyError(
                "Missing 'architecture' in "
                f"experiment: {experiment}"
            )

        key = (
            experiment["dataset"],
            experiment["architecture"],
        )

        if key in seen:
            raise ValueError(
                "Duplicate experiment configuration: "
                f"{key}"
            )

        seen.add(key)


# ==========================================================
# 4. Cache-path conversion
# ==========================================================

def get_prediction_cache_path(
    model_path: Path,
):
    """
    Mirror a model checkpoint path into saved_predictions.

    Example:
        saved_models/cifar10/resnet18/aug1/model1/final.pth

    becomes:
        saved_predictions/cifar10/resnet18/aug1/model1/
            final_predictions.npz
    """

    relative_path = model_path.relative_to(
        MODEL_ROOT
    )

    return (
        PREDICTION_ROOT
        / relative_path.parent
        / (
            f"{relative_path.stem}"
            "_predictions.npz"
        )
    )


def get_prf_cache_path(
    model_path: Path,
):
    """
    Mirror a model checkpoint path into saved_prfs.

    Example:
        saved_models/cifar10/resnet18/aug1/model1/final.pth

    becomes:
        saved_prfs/cifar10/resnet18/aug1/model1/
            final_prf.npz
    """

    relative_path = model_path.relative_to(
        MODEL_ROOT
    )

    return (
        PRF_ROOT
        / relative_path.parent
        / (
            f"{relative_path.stem}"
            "_prf.npz"
        )
    )


# ==========================================================
# 5. Discover REAL configured models
# ==========================================================

def discover_existing_models(
    dataset: str,
    architecture: str,
):
    """
    Check the filesystem for every model requested by config.

    Expected structure:
        MODEL_ROOT /
            dataset /
            architecture /
            augmentation /
            model_id /
            CHECKPOINT.pth

    Only models whose .pth file actually exists are returned.

    Missing files are printed and skipped.

    Returns
    -------
    list[dict]
    """

    entries = []

    architecture_root = (
        MODEL_ROOT
        / dataset
        / architecture
    )

    if not architecture_root.is_dir():

        print(
            "[WARNING] Architecture folder does not exist: "
            f"{architecture_root}"
        )

        return entries

    for augmentation in AUGMENTATIONS:

        augmentation_root = (
            architecture_root
            / augmentation
        )

        if not augmentation_root.is_dir():

            print(
                "[INFO] Augmentation folder absent; skipping: "
                f"{augmentation_root}"
            )

            continue

        for model_id in MODEL_IDS:

            model_path = (
                augmentation_root
                / model_id
                / f"{CHECKPOINT}.pth"
            )

            if not model_path.is_file():

                print(
                    "[WARNING] Missing configured checkpoint; "
                    f"skipping: {model_path}"
                )

                continue

            prediction_path = (
                get_prediction_cache_path(
                    model_path
                )
            )

            prf_path = (
                get_prf_cache_path(
                    model_path
                )
            )

            entries.append(
                {
                    "dataset": dataset,
                    "architecture": architecture,
                    "augmentation": augmentation,
                    "model": model_id,
                    "checkpoint": CHECKPOINT,

                    "model_path": model_path,
                    "prediction_path": prediction_path,
                    "prf_path": prf_path,
                }
            )

    return entries


# ==========================================================
# 6. Determine pair type
# ==========================================================

def get_pair_type(
    model_a: dict,
    model_b: dict,
):
    """
    within_aug:
        same augmentation

    between_aug:
        different augmentations
    """

    if (
        model_a["augmentation"]
        == model_b["augmentation"]
    ):
        return "within_aug"

    return "between_aug"


# ==========================================================
# 7. Generate pairs from REAL existing models
# ==========================================================

def generate_pairs_for_experiment(
    dataset: str,
    architecture: str,
):
    """
    Generate all unordered pairs among the configured models
    that ACTUALLY exist on disk.

    No assumption is made that there are always six models.

    Examples
    --------
    6 existing models:
        C(6, 2) = 15 pairs

    only aug1/model1-3:
        C(3, 2) = 3 pairs

    2 existing models:
        C(2, 2) = 1 pair

    0 or 1 existing model:
        0 pairs
    """

    model_entries = discover_existing_models(
        dataset=dataset,
        architecture=architecture,
    )

    print(
        f"  Existing configured models: "
        f"{len(model_entries)}"
    )

    for entry in model_entries:

        print(
            "    + "
            f"{entry['augmentation']}/"
            f"{entry['model']}/"
            f"{entry['checkpoint']}.pth"
        )

    if len(model_entries) < 2:

        print(
            "  [INFO] Fewer than two existing models; "
            "no pairs generated."
        )

        return [], model_entries

    pair_records = []

    for pair_index, (
        model_a,
        model_b,
    ) in enumerate(
        combinations(
            model_entries,
            2,
        ),
        start=1,
    ):

        pair_id = (
            f"{dataset}_"
            f"{architecture}_"
            f"{pair_index:03d}"
        )

        pair_records.append(
            {
                "pair_id": pair_id,

                "dataset": dataset,
                "architecture": architecture,

                "model_A": model_a["model"],
                "model_B": model_b["model"],

                "augmentation_A":
                    model_a["augmentation"],

                "augmentation_B":
                    model_b["augmentation"],

                "checkpoint_A":
                    model_a["checkpoint"],

                "checkpoint_B":
                    model_b["checkpoint"],

                "pair_type":
                    get_pair_type(
                        model_a,
                        model_b,
                    ),

                "model_path_A":
                    str(
                        model_a[
                            "model_path"
                        ]
                    ),

                "model_path_B":
                    str(
                        model_b[
                            "model_path"
                        ]
                    ),

                "prediction_path_A":
                    str(
                        model_a[
                            "prediction_path"
                        ]
                    ),

                "prediction_path_B":
                    str(
                        model_b[
                            "prediction_path"
                        ]
                    ),

                "prf_path_A":
                    str(
                        model_a[
                            "prf_path"
                        ]
                    ),

                "prf_path_B":
                    str(
                        model_b[
                            "prf_path"
                        ]
                    ),
            }
        )

    return (
        pair_records,
        model_entries,
    )


# ==========================================================
# 8. Main
# ==========================================================

def main():

    print()
    print("=" * 70)
    print("RQ2 FUNCTION PAIR GENERATION")
    print("=" * 70)

    print(
        f"Model root      : "
        f"{MODEL_ROOT}"
    )

    print(
        f"Prediction root : "
        f"{PREDICTION_ROOT}"
    )

    print(
        f"PRF root        : "
        f"{PRF_ROOT}"
    )

    print(
        f"Pair CSV        : "
        f"{PAIR_SAVE_PATH}"
    )

    print(
        f"Config experiments : "
        f"{len(FUNCTION_EXPERIMENTS)}"
    )

    print(
        f"Configured augmentations : "
        f"{AUGMENTATIONS}"
    )

    print(
        f"Configured model IDs     : "
        f"{MODEL_IDS}"
    )

    print(
        f"Configured checkpoint    : "
        f"{CHECKPOINT}"
    )

    validate_config()

    all_records = []

    total_existing_models = 0

    experiment_summaries = []


    # ======================================================
    # Generate pairs experiment by experiment
    # ======================================================

    for experiment in FUNCTION_EXPERIMENTS:

        dataset = (
            experiment["dataset"]
        )

        architecture = (
            experiment["architecture"]
        )

        print()
        print("=" * 70)

        print(
            f"Experiment: "
            f"{dataset} / {architecture}"
        )

        print("=" * 70)

        (
            records,
            model_entries,
        ) = generate_pairs_for_experiment(
            dataset=dataset,
            architecture=architecture,
        )

        total_existing_models += len(
            model_entries
        )

        within_count = sum(
            1
            for record in records
            if (
                record["pair_type"]
                == "within_aug"
            )
        )

        between_count = sum(
            1
            for record in records
            if (
                record["pair_type"]
                == "between_aug"
            )
        )

        print(
            f"  Generated pairs : "
            f"{len(records)}"
        )

        print(
            f"    within_aug     : "
            f"{within_count}"
        )

        print(
            f"    between_aug    : "
            f"{between_count}"
        )

        experiment_summaries.append(
            {
                "dataset": dataset,
                "architecture": architecture,
                "existing_models":
                    len(model_entries),
                "pairs":
                    len(records),
                "within_aug":
                    within_count,
                "between_aug":
                    between_count,
            }
        )

        all_records.extend(
            records
        )


    # ======================================================
    # Build final dataframe
    # ======================================================

    df = pd.DataFrame(
        all_records,
        columns=OUTPUT_COLUMNS,
    )


    # ======================================================
    # Consistency checks
    # ======================================================

    if not df.empty:

        if df["pair_id"].duplicated().any():

            duplicates = df.loc[
                df[
                    "pair_id"
                ].duplicated(),
                "pair_id",
            ].tolist()

            raise RuntimeError(
                "Duplicate pair IDs detected: "
                f"{duplicates}"
            )

        # A pair must never compare a checkpoint with itself.
        same_path_mask = (
            df["model_path_A"]
            == df["model_path_B"]
        )

        if same_path_mask.any():

            bad_pairs = df.loc[
                same_path_mask,
                "pair_id",
            ].tolist()

            raise RuntimeError(
                "Self-pairs detected: "
                f"{bad_pairs}"
            )


    # ======================================================
    # Save CSV
    # ======================================================

    SAVE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        PAIR_SAVE_PATH,
        index=False,
    )


    # ======================================================
    # Overall summary
    # ======================================================

    total_within = sum(
        item["within_aug"]
        for item in experiment_summaries
    )

    total_between = sum(
        item["between_aug"]
        for item in experiment_summaries
    )

    print()
    print("=" * 70)
    print("PAIR GENERATION FINISHED")
    print("=" * 70)

    print(
        f"Existing configured models : "
        f"{total_existing_models}"
    )

    print(
        f"Total pairs                : "
        f"{len(df)}"
    )

    print(
        f"Within-aug pairs           : "
        f"{total_within}"
    )

    print(
        f"Between-aug pairs          : "
        f"{total_between}"
    )

    print(
        f"Saved to                   : "
        f"{PAIR_SAVE_PATH}"
    )

    print()
    print(
        "Per-experiment summary:"
    )

    for item in experiment_summaries:

        print(
            "  "
            f"{item['dataset']} / "
            f"{item['architecture']}: "
            f"models={item['existing_models']}, "
            f"pairs={item['pairs']}, "
            f"within={item['within_aug']}, "
            f"between={item['between_aug']}"
        )

    print("=" * 70)


# ==========================================================
# Entry
# ==========================================================

if __name__ == "__main__":

    main()
