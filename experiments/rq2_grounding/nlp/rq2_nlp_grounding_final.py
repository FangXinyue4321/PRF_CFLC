#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ2 NLP Grounding-by-Design Analysis

Input:
    <workspace>/rq2/grounding_pairs.csv

Outputs:
    <workspace>/rq2_results/rq2_nlp_grounding_summary.xlsx
    <workspace>/rq2_results/rq2_nlp_grounding_pair_details.xlsx

This analysis never reloads AG News or MNLI. It consumes only the
already-generated PRF caches listed in the pair manifest.
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path
import numpy as np
import pandas as pd

from analysis.similarity import load_prf, compute_cflc

PAIR_PATH = Path(legacy_path('rq2/grounding_pairs.csv'))
RESULT_ROOT = Path(legacy_path('rq2_results'))
SUMMARY_OUTPUT = RESULT_ROOT / "rq2_nlp_grounding_summary.xlsx"
DETAIL_OUTPUT = RESULT_ROOT / "rq2_nlp_grounding_pair_details.xlsx"

REQUIRED_PAIR_COLUMNS = {
    "pair_id", "experiment", "dataset",
    "architecture_A", "architecture_B",
    "augmentation_A", "augmentation_B",
    "model_A", "model_B",
    "checkpoint_A", "checkpoint_B",
    "corruption_A", "corruption_B",
    "comparison", "pair_type",
    "prf_path_A", "prf_path_B",
}

EXPECTED_DATASETS = {"agnews", "mnli"}


def validate_manifest(df):
    missing = REQUIRED_PAIR_COLUMNS - set(df.columns)
    if missing:
        raise KeyError(f"Missing pair-manifest columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Grounding pair manifest is empty.")
    bad_ds = set(df["dataset"].astype(str)) - EXPECTED_DATASETS
    if bad_ds:
        raise ValueError(f"Unexpected non-NLP datasets in manifest: {sorted(bad_ds)}")
    if df["pair_id"].duplicated().any():
        raise ValueError("Duplicate pair IDs found in grounding manifest.")

    # epoch_3 must never participate in MNLI training-grounding pairs.
    mnli = df["dataset"].astype(str).eq("mnli")
    epoch3 = (
        df["checkpoint_A"].astype(str).eq("epoch_3")
        | df["checkpoint_B"].astype(str).eq("epoch_3")
    )
    if (mnli & epoch3).any():
        bad = df.loc[mnli & epoch3, "pair_id"].tolist()
        raise ValueError(f"MNLI epoch_3 unexpectedly appears in pairs: {bad[:10]}")


def inspect_prf_cache(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"PRF cache not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "prf" not in data.files:
            raise KeyError(f"Missing 'prf' key: {path}")
        prf = np.asarray(data["prf"])
        metadata = {}
        for key in ("dataset", "architecture", "architecture_folder",
                    "augmentation", "param_name", "model_path"):
            if key in data.files:
                value = np.asarray(data[key])
                metadata[key] = str(value.item()) if value.ndim == 0 else str(value)
    if prf.ndim != 2:
        raise ValueError(f"PRF must be 2-D, got {prf.shape}: {path}")
    if prf.shape[0] == 0 or prf.shape[1] == 0:
        raise ValueError(f"Empty PRF matrix: {path}")
    if not np.isfinite(prf).all():
        raise ValueError(f"PRF contains NaN/Inf: {path}")
    return prf.shape, metadata


def validate_cache_against_row(row, side, path, metadata):
    expected_dataset = str(row["dataset"])
    if "dataset" in metadata and metadata["dataset"] != expected_dataset:
        raise ValueError(
            f"{side} PRF dataset metadata mismatch: "
            f"{metadata['dataset']} != {expected_dataset}: {path}"
        )

    expected_arch = str(row[f"architecture_{side}"])
    # Cache architecture may be "bert"/"albert", while pair manifest uses folder names.
    # architecture_folder, when present, is the exact comparable field.
    if "architecture_folder" in metadata:
        if metadata["architecture_folder"] != expected_arch:
            raise ValueError(
                f"{side} PRF architecture-folder mismatch: "
                f"{metadata['architecture_folder']} != {expected_arch}: {path}"
            )

    # Do NOT hard-fail on the cached "augmentation" metadata.
    # Historical NLP cache generators used descriptive/default values such as
    # "none" even though the canonical aug1/aug2 identity is encoded reliably
    # in the cache path and the pair manifest. The path/manifest is therefore
    # the source of truth for augmentation identity.
    expected_aug = str(row[f"augmentation_{side}"])
    path_parts = set(path.parts)
    if expected_aug in {"aug1", "aug2"} and expected_aug not in path_parts:
        # Corrupt caches live below aug1/corrupt/... and still contain aug1
        # in their canonical path, so this remains valid for those pairs.
        raise ValueError(
            f"{side} PRF path does not contain expected augmentation "
            f"{expected_aug}: {path}"
        )


def compute_one(row):
    path_a = Path(str(row["prf_path_A"]))
    path_b = Path(str(row["prf_path_B"]))

    shape_a, meta_a = inspect_prf_cache(path_a)
    shape_b, meta_b = inspect_prf_cache(path_b)
    validate_cache_against_row(row, "A", path_a, meta_a)
    validate_cache_against_row(row, "B", path_b, meta_b)

    if shape_a != shape_b:
        raise ValueError(
            f"PRF shape mismatch for {row['pair_id']}: {shape_a} vs {shape_b}"
        )

    prf_a = load_prf(path_a)
    prf_b = load_prf(path_b)
    result = compute_cflc(prf_a, prf_b)

    out = row.to_dict()
    out["prf_shape_A"] = str(shape_a)
    out["prf_shape_B"] = str(shape_b)
    out["CFLC"] = float(result["mean"])
    return out


def build_summaries(detail_df):
    outputs = {}
    specs = {
        "augmentation": [
            "dataset", "architecture_A", "comparison",
            "augmentation_A", "augmentation_B"
        ],
        "training_epoch": [
            "dataset", "architecture_A", "augmentation_A",
            "checkpoint_A", "checkpoint_B", "comparison"
        ],
        "label_corruption": [
            "dataset", "architecture_A",
            "corruption_A", "corruption_B", "comparison"
        ],
        "architecture": [
            "dataset", "architecture_A", "architecture_B",
            "augmentation_A", "comparison", "pair_type"
        ],
    }
    for experiment, group_cols in specs.items():
        df = detail_df[detail_df["experiment"] == experiment]
        if not df.empty:
            outputs[experiment] = (
                df.groupby(group_cols, dropna=False)["CFLC"]
                .agg(mean_CFLC="mean", std_CFLC="std", n_pairs="count")
                .reset_index()
            )
    return outputs


def save_outputs(results, failed):
    if not results:
        return
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    detail_df = pd.DataFrame(results)
    summaries = build_summaries(detail_df)

    with pd.ExcelWriter(DETAIL_OUTPUT, engine="openpyxl") as writer:
        for exp, df in detail_df.groupby("experiment", sort=False):
            df.to_excel(writer, sheet_name=exp[:31], index=False)
        if failed:
            pd.DataFrame(failed).to_excel(
                writer, sheet_name="failed_pairs", index=False
            )

    with pd.ExcelWriter(SUMMARY_OUTPUT, engine="openpyxl") as writer:
        for exp, df in summaries.items():
            df.to_excel(writer, sheet_name=exp[:31], index=False)


def main():
    print("=" * 80)
    print("RQ2 NLP GROUNDING ANALYSIS")
    print("=" * 80)

    if not PAIR_PATH.is_file():
        raise FileNotFoundError(f"Grounding pair CSV not found: {PAIR_PATH}")

    pair_df = pd.read_csv(PAIR_PATH)
    validate_manifest(pair_df)
    print(f"Found {len(pair_df)} validated NLP grounding pairs.")

    results, failed = [], []
    experiments = list(pair_df["experiment"].drop_duplicates())

    for i, exp in enumerate(experiments, start=1):
        exp_df = pair_df[pair_df["experiment"] == exp]
        print(f"\nEXPERIMENT {i}/{len(experiments)}: {exp} ({len(exp_df)} pairs)")

        for j, (_, row) in enumerate(exp_df.iterrows(), start=1):
            try:
                result = compute_one(row)
                results.append(result)
                print(
                    f"  {j}/{len(exp_df)} {row['pair_id']} "
                    f"CFLC={result['CFLC']:.6f}"
                )
            except Exception as e:
                print(f"  [ERROR] {row['pair_id']}: {type(e).__name__}: {e}")
                failed.append({
                    "pair_id": row["pair_id"],
                    "experiment": exp,
                    "dataset": row["dataset"],
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                })

        save_outputs(results, failed)
        print(f"[SAVED AFTER EXPERIMENT] {exp}")

    if not results:
        raise RuntimeError("No grounding pair was analyzed successfully.")

    save_outputs(results, failed)
    print("\n" + "=" * 80)
    print(f"Successful pairs : {len(results)}")
    print(f"Failed pairs     : {len(failed)}")
    print(f"Summary Excel    : {SUMMARY_OUTPUT}")
    print(f"Detail Excel     : {DETAIL_OUTPUT}")
    print("=" * 80)


if __name__ == "__main__":
    main()
