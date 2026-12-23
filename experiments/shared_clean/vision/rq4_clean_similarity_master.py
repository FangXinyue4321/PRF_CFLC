#!/usr/bin/env python3
"""
RQ4 Step 1: Build clean similarity master for corruption experiments.

Inputs
------
<workspace>/rq3/function_extended_results.xlsx
<workspace>/rq4/*.xlsx  (configurable below)

Only datasets with corruption benchmarks are retained:
    cifar10, cifar100, tinyimagenet

Expected total pairs:
    153 + 153 + 66 = 372

Output
------
<workspace>/rq4/clean_similarity_master.xlsx
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path
import pandas as pd
import numpy as np

RQ3_RESULTS = Path(legacy_path('rq3/function_extended_results.xlsx'))
RQ4_ROOT = Path(legacy_path('rq4'))
OUT_PATH = RQ4_ROOT / "clean_similarity_master.xlsx"

# Put/copy the six baseline result files here, or change these paths.
BASELINES = {
    "CKA": (
        RQ4_ROOT / "cka_results.xlsx",
        "extended_pairs",
        "CKA",
    ),
    "PWCCA": (
        RQ4_ROOT / "pwcca_results.xlsx",
        "extended_pairs",
        "PWCCA",
    ),
    "RSA": (
        RQ4_ROOT / "rsa_results.xlsx",
        "extended_pairs",
        "RSA",
    ),
    "Procrustes": (
        RQ4_ROOT / "procrustes_results.xlsx",
        "extended_pairs",
        "Procrustes_similarity",
    ),
    "kNN_Jaccard": (
        RQ4_ROOT / "knn_jaccard_results.xlsx",
        "extended_pairs",
        "kNN_Jaccard",
    ),
    "GULP": (
        RQ4_ROOT / "gulp_results.xlsx",
        "extended_pairs",
        "GULP_similarity",
    ),
}

RQ4_DATASETS = ["cifar10", "cifar100", "tinyimagenet"]
EXPECTED_COUNTS = {"cifar10": 153, "cifar100": 153, "tinyimagenet": 66}
EXPECTED_TOTAL = sum(EXPECTED_COUNTS.values())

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


def require_unique_pair_id(df, name):
    if "pair_id" not in df.columns:
        raise KeyError(f"{name}: missing pair_id")
    if df["pair_id"].isna().any():
        raise ValueError(f"{name}: pair_id contains NA")
    dup = df[df["pair_id"].duplicated(keep=False)]["pair_id"].tolist()
    if dup:
        raise ValueError(f"{name}: duplicate pair_id, first examples: {dup[:10]}")


def main():
    RQ4_ROOT.mkdir(parents=True, exist_ok=True)

    if not RQ3_RESULTS.exists():
        raise FileNotFoundError(f"Missing RQ3 results:\n{RQ3_RESULTS}")

    base = pd.read_excel(RQ3_RESULTS, sheet_name="pair_results")
    require_unique_pair_id(base, "RQ3 pair_results")

    missing_meta = [c for c in META_COLUMNS if c not in base.columns]
    if missing_meta:
        raise KeyError(f"RQ3 pair_results missing metadata columns: {missing_meta}")
    if "CFLC" not in base.columns:
        raise KeyError("RQ3 pair_results missing CFLC")

    base = base[base["dataset"].isin(RQ4_DATASETS)].copy()
    master = base[META_COLUMNS + ["CFLC"]].copy()

    print("=" * 80)
    print("RQ4 CLEAN SIMILARITY MASTER")
    print("=" * 80)
    print("Base pair counts:")
    print(master["dataset"].value_counts().sort_index().to_string())

    for dataset, expected in EXPECTED_COUNTS.items():
        got = int((master["dataset"] == dataset).sum())
        if got != expected:
            raise ValueError(f"{dataset}: expected {expected} pairs, got {got}")

    if len(master) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} total pairs, got {len(master)}")

    for method, (path, sheet, source_col) in BASELINES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"\nMissing {method} result file:\n{path}\n"
                "Copy the uploaded baseline result file to this path "
                "or edit BASELINES at the top of this script."
            )

        df = pd.read_excel(path, sheet_name=sheet)
        require_unique_pair_id(df, method)

        if source_col not in df.columns:
            raise KeyError(
                f"{method}: expected similarity column '{source_col}', "
                f"available columns: {list(df.columns)}"
            )

        df = df[df["dataset"].isin(RQ4_DATASETS)][["pair_id", source_col]].copy()
        df = df.rename(columns={source_col: method})

        before = len(master)
        master = master.merge(df, on="pair_id", how="left", validate="one_to_one")
        if len(master) != before:
            raise RuntimeError(f"{method}: merge changed pair count")

        n_missing = int(master[method].isna().sum())
        if n_missing:
            bad = master.loc[master[method].isna(), "pair_id"].head(10).tolist()
            raise ValueError(f"{method}: {n_missing} missing pair values; examples={bad}")

        if not np.isfinite(master[method].to_numpy(dtype=float)).all():
            raise ValueError(f"{method}: non-finite similarity values detected")

        print(f"[OK] {method:12s}: {len(df)} pair values merged")

    similarity_cols = ["CFLC"] + list(BASELINES.keys())

    # Final validation: exact pair IDs are unique and all similarities present.
    require_unique_pair_id(master, "clean master")
    if master[similarity_cols].isna().any().any():
        raise ValueError("Final clean master contains missing similarity values")

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        master.to_excel(writer, sheet_name="clean_similarity", index=False)

        summary = (
            master.groupby("dataset", dropna=False)
            .agg(n_pairs=("pair_id", "size"))
            .reset_index()
        )
        summary.to_excel(writer, sheet_name="validation", index=False)

    print("\nSaved:")
    print(OUT_PATH)
    print(f"Total RQ4 pairs: {len(master)}")
    print("Similarity methods:", ", ".join(similarity_cols))


if __name__ == "__main__":
    main()
