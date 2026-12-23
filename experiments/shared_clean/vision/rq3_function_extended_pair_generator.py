"""
RQ3 Extended Function Pair Generator

Purpose
-------
Generate model pairs for the RQ3 extended functional analysis.

Compared with the original RQ2 pair generator, this script allows
comparisons ACROSS ARCHITECTURES within the SAME dataset.

Important design rule
---------------------
Pairs are NEVER generated across different datasets.

For each dataset:
    1. Read all dataset/architecture settings from the existing
       RQ2 function config.
    2. Discover all configured final checkpoints that actually exist.
    3. Require the corresponding prediction cache and PRF cache to exist.
    4. Pool models from all configured architectures of that dataset.
    5. Generate every unordered pair in the pooled model set.
    6. Record whether the pair is:
           - same architecture or cross architecture
           - same augmentation or cross augmentation
    7. Save direct paths for model, prediction cache, and PRF cache.

This script intentionally reuses:
    configs/rq2_function_config.py

A new RQ3 config file is NOT required as long as the RQ3 experiment
scope uses the same datasets, architectures, augmentations, model IDs,
and checkpoint name as RQ2.
"""
from project_paths import legacy_path, input_root, runtime_root

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from configs.rq2_function_config import (
    FUNCTION_EXPERIMENTS,
    AUGMENTATIONS,
    MODEL_IDS,
    CHECKPOINT,
)

MODEL_ROOT = Path(legacy_path('saved_models'))
PREDICTION_ROOT = Path(legacy_path('saved_predictions'))
PRF_ROOT = Path(legacy_path('saved_prfs'))
SAVE_ROOT = Path(legacy_path('rq3'))
PAIR_SAVE_PATH = SAVE_ROOT / "function_extended_pairs.csv"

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
    "model_path_A",
    "model_path_B",
    "prediction_path_A",
    "prediction_path_B",
    "prf_path_A",
    "prf_path_B",
]


def validate_config():
    if not FUNCTION_EXPERIMENTS:
        raise ValueError("FUNCTION_EXPERIMENTS is empty.")
    if not AUGMENTATIONS:
        raise ValueError("AUGMENTATIONS is empty.")
    if len(MODEL_IDS) < 2:
        raise ValueError("At least two MODEL_IDS are required.")
    if not CHECKPOINT:
        raise ValueError("CHECKPOINT must not be empty.")

    seen = set()
    for experiment in FUNCTION_EXPERIMENTS:
        if "dataset" not in experiment:
            raise KeyError(f"Missing 'dataset' in experiment: {experiment}")
        if "architecture" not in experiment:
            raise KeyError(f"Missing 'architecture' in experiment: {experiment}")
        key = (experiment["dataset"], experiment["architecture"])
        if key in seen:
            raise ValueError(f"Duplicate experiment configuration: {key}")
        seen.add(key)


def get_dataset_architectures():
    grouped = defaultdict(list)
    for experiment in FUNCTION_EXPERIMENTS:
        grouped[experiment["dataset"]].append(experiment["architecture"])
    return dict(grouped)


def get_prediction_cache_path(model_path: Path):
    relative_path = model_path.relative_to(MODEL_ROOT)
    return (
        PREDICTION_ROOT
        / relative_path.parent
        / f"{relative_path.stem}_predictions.npz"
    )


def get_prf_cache_path(model_path: Path):
    relative_path = model_path.relative_to(MODEL_ROOT)
    return (
        PRF_ROOT
        / relative_path.parent
        / f"{relative_path.stem}_prf.npz"
    )


def discover_existing_models(dataset: str, architecture: str):
    entries = []
    architecture_root = MODEL_ROOT / dataset / architecture

    if not architecture_root.is_dir():
        print(f"[WARNING] Architecture folder does not exist: {architecture_root}")
        return entries

    for augmentation in AUGMENTATIONS:
        augmentation_root = architecture_root / augmentation
        if not augmentation_root.is_dir():
            print(f"[INFO] Augmentation folder absent; skipping: {augmentation_root}")
            continue

        for model_id in MODEL_IDS:
            model_path = augmentation_root / model_id / f"{CHECKPOINT}.pth"
            if not model_path.is_file():
                print(f"[WARNING] Missing checkpoint; skipping: {model_path}")
                continue

            prediction_path = get_prediction_cache_path(model_path)
            prf_path = get_prf_cache_path(model_path)

            missing_cache = False
            if not prediction_path.is_file():
                print(f"[WARNING] Missing prediction cache; skipping model: {prediction_path}")
                missing_cache = True
            if not prf_path.is_file():
                print(f"[WARNING] Missing PRF cache; skipping model: {prf_path}")
                missing_cache = True
            if missing_cache:
                continue

            entries.append({
                "dataset": dataset,
                "architecture": architecture,
                "augmentation": augmentation,
                "model": model_id,
                "checkpoint": CHECKPOINT,
                "model_path": model_path,
                "prediction_path": prediction_path,
                "prf_path": prf_path,
            })

    return entries


def classify_pair(model_a: dict, model_b: dict):
    same_architecture = model_a["architecture"] == model_b["architecture"]
    same_augmentation = model_a["augmentation"] == model_b["augmentation"]

    architecture_relation = "same_arch" if same_architecture else "cross_arch"
    augmentation_relation = "within_aug" if same_augmentation else "between_aug"
    pair_type = f"{architecture_relation}_{augmentation_relation}"

    return {
        "same_architecture": same_architecture,
        "same_augmentation": same_augmentation,
        "architecture_relation": architecture_relation,
        "augmentation_relation": augmentation_relation,
        "pair_type": pair_type,
    }


def generate_pairs_for_dataset(dataset: str, architectures: list[str]):
    dataset_models = []
    architecture_counts = {}

    print()
    print(f"Dataset: {dataset}")
    print(f"Configured architectures: {architectures}")

    for architecture in architectures:
        entries = discover_existing_models(dataset=dataset, architecture=architecture)
        architecture_counts[architecture] = len(entries)
        dataset_models.extend(entries)

        print(f"  {architecture}: {len(entries)} usable models")
        for entry in entries:
            print(
                "    + "
                f"{entry['augmentation']}/{entry['model']}/{entry['checkpoint']}.pth"
            )

    print(f"  Total usable models in {dataset}: {len(dataset_models)}")

    if len(dataset_models) < 2:
        print("  [INFO] Fewer than two usable models; no pairs generated.")
        return [], dataset_models, architecture_counts

    pair_records = []

    for pair_index, (model_a, model_b) in enumerate(
        combinations(dataset_models, 2), start=1
    ):
        relation = classify_pair(model_a, model_b)
        pair_id = f"{dataset}_{pair_index:04d}"

        pair_records.append({
            "pair_id": pair_id,
            "dataset": dataset,
            "architecture_A": model_a["architecture"],
            "architecture_B": model_b["architecture"],
            "model_A": model_a["model"],
            "model_B": model_b["model"],
            "augmentation_A": model_a["augmentation"],
            "augmentation_B": model_b["augmentation"],
            "checkpoint_A": model_a["checkpoint"],
            "checkpoint_B": model_b["checkpoint"],
            "same_architecture": relation["same_architecture"],
            "same_augmentation": relation["same_augmentation"],
            "architecture_relation": relation["architecture_relation"],
            "augmentation_relation": relation["augmentation_relation"],
            "pair_type": relation["pair_type"],
            "model_path_A": str(model_a["model_path"]),
            "model_path_B": str(model_b["model_path"]),
            "prediction_path_A": str(model_a["prediction_path"]),
            "prediction_path_B": str(model_b["prediction_path"]),
            "prf_path_A": str(model_a["prf_path"]),
            "prf_path_B": str(model_b["prf_path"]),
        })

    return pair_records, dataset_models, architecture_counts


def validate_output_dataframe(df: pd.DataFrame):
    if df.empty:
        return

    if df["pair_id"].duplicated().any():
        duplicates = df.loc[df["pair_id"].duplicated(), "pair_id"].tolist()
        raise RuntimeError(f"Duplicate pair IDs detected: {duplicates}")

    same_model_path = df["model_path_A"] == df["model_path_B"]
    if same_model_path.any():
        bad_pairs = df.loc[same_model_path, "pair_id"].tolist()
        raise RuntimeError(f"Self-pairs detected: {bad_pairs}")

    for row in df.itertuples(index=False):
        dataset_token = f"/{row.dataset}/"
        if dataset_token not in row.model_path_A or dataset_token not in row.model_path_B:
            raise RuntimeError(
                f"Cross-dataset or malformed path detected in pair {row.pair_id}"
            )


def main():
    print()
    print("=" * 72)
    print("RQ3 EXTENDED FUNCTION PAIR GENERATION")
    print("=" * 72)
    print(f"Model root      : {MODEL_ROOT}")
    print(f"Prediction root : {PREDICTION_ROOT}")
    print(f"PRF root        : {PRF_ROOT}")
    print(f"Pair CSV        : {PAIR_SAVE_PATH}")
    print(f"Configured augmentations : {AUGMENTATIONS}")
    print(f"Configured model IDs     : {MODEL_IDS}")
    print(f"Configured checkpoint    : {CHECKPOINT}")

    validate_config()
    dataset_architectures = get_dataset_architectures()

    print()
    print("Datasets and architectures:")
    for dataset, architectures in dataset_architectures.items():
        print(f"  {dataset}: {architectures}")

    all_records = []
    dataset_summaries = []

    for dataset, architectures in dataset_architectures.items():
        print()
        print("=" * 72)
        records, dataset_models, architecture_counts = generate_pairs_for_dataset(
            dataset=dataset,
            architectures=architectures,
        )

        same_arch_count = sum(1 for r in records if r["same_architecture"])
        cross_arch_count = sum(1 for r in records if not r["same_architecture"])
        within_aug_count = sum(1 for r in records if r["same_augmentation"])
        between_aug_count = sum(1 for r in records if not r["same_augmentation"])

        type_counts = defaultdict(int)
        for record in records:
            type_counts[record["pair_type"]] += 1

        print()
        print(f"  Generated pairs : {len(records)}")
        print(f"    same_arch      : {same_arch_count}")
        print(f"    cross_arch     : {cross_arch_count}")
        print(f"    within_aug     : {within_aug_count}")
        print(f"    between_aug    : {between_aug_count}")
        print("    pair types:")
        for pair_type in [
            "same_arch_within_aug",
            "same_arch_between_aug",
            "cross_arch_within_aug",
            "cross_arch_between_aug",
        ]:
            print(f"      {pair_type}: {type_counts[pair_type]}")

        dataset_summaries.append({
            "dataset": dataset,
            "architectures": architectures,
            "architecture_counts": architecture_counts,
            "usable_models": len(dataset_models),
            "pairs": len(records),
            "same_arch": same_arch_count,
            "cross_arch": cross_arch_count,
        })

        all_records.extend(records)

    df = pd.DataFrame(all_records, columns=OUTPUT_COLUMNS)
    validate_output_dataframe(df)

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(PAIR_SAVE_PATH, index=False)

    total_same_arch = int(df["same_architecture"].sum()) if not df.empty else 0
    total_cross_arch = len(df) - total_same_arch
    total_within_aug = int(df["same_augmentation"].sum()) if not df.empty else 0
    total_between_aug = len(df) - total_within_aug

    print()
    print("=" * 72)
    print("PAIR GENERATION FINISHED")
    print("=" * 72)
    print(f"Total pairs        : {len(df)}")
    print(f"Same-architecture  : {total_same_arch}")
    print(f"Cross-architecture : {total_cross_arch}")
    print(f"Within-augmentation: {total_within_aug}")
    print(f"Between-augmentation: {total_between_aug}")
    print(f"Saved to           : {PAIR_SAVE_PATH}")

    print()
    print("Per-dataset summary:")
    for item in dataset_summaries:
        print()
        print(f"  {item['dataset']}:")
        print(f"    architectures : {item['architectures']}")
        print(f"    model counts  : {item['architecture_counts']}")
        print(f"    usable models : {item['usable_models']}")
        print(f"    total pairs   : {item['pairs']}")
        print(f"    same_arch     : {item['same_arch']}")
        print(f"    cross_arch    : {item['cross_arch']}")

    print("=" * 72)


if __name__ == "__main__":
    main()
