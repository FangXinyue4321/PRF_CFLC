# ============================================================
# rq1_convergence_threshold_statistics.py
#
# RQ1 — Convergence threshold statistics
#
# Purpose:
#   Scan all individual convergence Excel files and calculate:
#
#   1. For every model and every layer:
#        first K reaching cosine >= 0.90
#        first K reaching cosine >= 0.95
#
#   2. Layer-wise summary:
#        mean / median / std / min / max
#
#   3. Classifier-specific cumulative statistics:
#        how many models reach each threshold by
#        K <= 1, 2, 5, 10, 15, 20, 25
#
#   4. Key manuscript statistics:
#        classifier: K <= 2 reaches 0.90
#        classifier: K <= 5 reaches 0.95
#
# Input directory:
#   <workspace>/rq1/fig1
#
# Output:
#   rq1_convergence_threshold_statistics.xlsx
#
# IMPORTANT:
#   Aggregated summary/output files are excluded automatically.
# ============================================================

from project_paths import legacy_path, input_root, runtime_root
import os
import glob
import re

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

INPUT_DIR = (
    legacy_path("rq1/fig1")
)

OUTPUT_FILE = os.path.join(
    INPUT_DIR,
    "rq1_convergence_threshold_statistics.xlsx",
)


# ============================================================
# Configuration
# ============================================================

THRESHOLDS = [
    0.90,
    0.95,
]

K_CUTOFFS = [
    1,
    2,
    5,
    10,
    15,
    20,
    25,
]

LAYER_ORDER = [
    "early",
    "middle",
    "late",
    "classifier",
]


# ============================================================
# Files that must NOT be treated as individual model files
# ============================================================

EXCLUDED_FILENAMES = {

    "rq1_convergence_summary.xlsx",

    "rq1_convergence_threshold_statistics.xlsx",
}


# ============================================================
# Required columns
# ============================================================

REQUIRED_COLUMNS = {

    "type",
    "perturbation_number",
    "mean_cosine",
    "layer_key",
}


# ============================================================
# Utility: clean model name from filename
# ============================================================

def infer_model_name(file_path):

    name = os.path.basename(
        file_path
    )

    name = os.path.splitext(
        name
    )[0]

    # Remove common prefix
    name = re.sub(
        r"^rq1_",
        "",
        name,
        flags=re.IGNORECASE,
    )

    # Remove common suffix
    name = re.sub(
        r"_convergence$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    return name


# ============================================================
# Scan Excel files
# ============================================================

def scan_files():

    pattern = os.path.join(
        INPUT_DIR,
        "*.xlsx",
    )

    all_files = sorted(
        glob.glob(pattern)
    )

    files = []

    for file_path in all_files:

        filename = os.path.basename(
            file_path
        )

        # ----------------------------------------------------
        # Skip temporary Excel files
        # ----------------------------------------------------

        if filename.startswith("~$"):
            continue

        # ----------------------------------------------------
        # Skip known aggregate/output files
        # ----------------------------------------------------

        if filename in EXCLUDED_FILENAMES:
            continue

        files.append(
            file_path
        )

    print("=" * 76)
    print("RQ1 CONVERGENCE THRESHOLD STATISTICS")
    print("=" * 76)

    print(
        f"\nInput directory:\n{INPUT_DIR}"
    )

    print(
        f"\nCandidate Excel files: {len(files)}"
    )

    for f in files:

        print(
            "  -",
            os.path.basename(f)
        )

    return files


# ============================================================
# Validate one file
# ============================================================

def load_one_file(
    file_path,
):

    df = pd.read_excel(
        file_path
    )

    missing = (
        REQUIRED_COLUMNS
        - set(df.columns)
    )

    if missing:

        raise ValueError(
            f"{os.path.basename(file_path)} "
            f"is missing columns: "
            f"{sorted(missing)}"
        )

    # --------------------------------------------------------
    # Normalize strings
    # --------------------------------------------------------

    df["type"] = (
        df["type"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["layer_key"] = (
        df["layer_key"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------------
    # Numerical columns
    # --------------------------------------------------------

    df["perturbation_number"] = (
        pd.to_numeric(
            df["perturbation_number"],
            errors="raise",
        )
    )

    df["mean_cosine"] = (
        pd.to_numeric(
            df["mean_cosine"],
            errors="raise",
        )
    )

    # --------------------------------------------------------
    # Validate similarity range
    # --------------------------------------------------------

    if (
        (df["mean_cosine"] < 0).any()
        or
        (df["mean_cosine"] > 1).any()
    ):

        raise ValueError(
            f"{os.path.basename(file_path)} "
            "contains mean_cosine outside [0, 1]."
        )

    return df


# ============================================================
# Find first K reaching threshold
# ============================================================

def first_k_reaching_threshold(
    curve,
    threshold,
):

    reached = curve[
        curve["mean_cosine"]
        >= threshold
    ]

    if reached.empty:

        return np.nan

    return int(
        reached[
            "perturbation_number"
        ].min()
    )


# ============================================================
# Process all individual model files
# ============================================================

def collect_threshold_data(
    files,
):

    records = []

    file_check_records = []

    for file_path in files:

        filename = os.path.basename(
            file_path
        )

        model_name = infer_model_name(
            file_path
        )

        print(
            f"\nProcessing: {filename}"
        )

        try:

            df = load_one_file(
                file_path
            )

            # ------------------------------------------------
            # Only PRF rows are relevant here
            # ------------------------------------------------

            prf_df = df[
                df["type"] == "PRF"
            ].copy()

            if prf_df.empty:

                raise ValueError(
                    "No PRF rows found."
                )

            available_layers = set(
                prf_df[
                    "layer_key"
                ].unique()
            )

            missing_layers = (
                set(LAYER_ORDER)
                - available_layers
            )

            if missing_layers:

                raise ValueError(
                    "Missing layer_key values: "
                    f"{sorted(missing_layers)}"
                )

            # ------------------------------------------------
            # Process four unified layer positions
            # ------------------------------------------------

            for layer_key in LAYER_ORDER:

                curve = prf_df[
                    prf_df["layer_key"]
                    == layer_key
                ].copy()

                curve = curve.sort_values(
                    "perturbation_number"
                )

                row = {

                    "model": model_name,

                    "source_file": filename,

                    "layer_key": layer_key,
                }

                for threshold in THRESHOLDS:

                    column_name = (
                        f"K_{threshold:.2f}"
                    )

                    row[column_name] = (
                        first_k_reaching_threshold(
                            curve,
                            threshold,
                        )
                    )

                records.append(
                    row
                )

            file_check_records.append({

                "source_file": filename,

                "model": model_name,

                "status": "OK",

                "n_rows": len(df),

                "n_prf_rows": len(prf_df),

                "layers_found": ", ".join(
                    sorted(
                        available_layers
                    )
                ),
            })

        except Exception as e:

            print(
                f"  ERROR: {e}"
            )

            file_check_records.append({

                "source_file": filename,

                "model": model_name,

                "status": "ERROR",

                "error": str(e),
            })

    threshold_df = pd.DataFrame(
        records
    )

    file_check_df = pd.DataFrame(
        file_check_records
    )

    return (
        threshold_df,
        file_check_df,
    )


# ============================================================
# Layer-wise threshold summary
# ============================================================

def make_layer_summary(
    threshold_df,
):

    rows = []

    for layer_key in LAYER_ORDER:

        layer_data = threshold_df[
            threshold_df["layer_key"]
            == layer_key
        ]

        for threshold in THRESHOLDS:

            column = (
                f"K_{threshold:.2f}"
            )

            values = (
                layer_data[
                    column
                ]
                .dropna()
                .astype(float)
            )

            rows.append({

                "layer_key":
                    layer_key,

                "threshold":
                    threshold,

                "n_models":
                    len(layer_data),

                "n_reached":
                    len(values),

                "mean_K":
                    values.mean(),

                "median_K":
                    values.median(),

                "std_K":
                    values.std(
                        ddof=1
                    ),

                "min_K":
                    values.min(),

                "max_K":
                    values.max(),
            })

    return pd.DataFrame(
        rows
    )


# ============================================================
# Cumulative threshold statistics
#
# Example:
#   threshold = 0.90
#   cutoff_K = 2
#
# means:
#   how many models have already reached >=0.90 by K<=2?
# ============================================================

def make_cumulative_summary(
    threshold_df,
):

    rows = []

    for layer_key in LAYER_ORDER:

        layer_data = threshold_df[
            threshold_df["layer_key"]
            == layer_key
        ]

        total_models = len(
            layer_data
        )

        for threshold in THRESHOLDS:

            column = (
                f"K_{threshold:.2f}"
            )

            for cutoff in K_CUTOFFS:

                reached = (
                    layer_data[
                        column
                    ].notna()
                    &
                    (
                        layer_data[
                            column
                        ]
                        <= cutoff
                    )
                )

                n_reached = int(
                    reached.sum()
                )

                proportion = (
                    n_reached
                    / total_models
                    if total_models > 0
                    else np.nan
                )

                rows.append({

                    "layer_key":
                        layer_key,

                    "threshold":
                        threshold,

                    "K_cutoff":
                        cutoff,

                    "n_reached":
                        n_reached,

                    "n_total":
                        total_models,

                    "proportion":
                        proportion,

                    "percentage":
                        proportion * 100,
                })

    return pd.DataFrame(
        rows
    )


# ============================================================
# Classifier-only statistics
# ============================================================

def make_classifier_summary(
    threshold_df,
):

    classifier = threshold_df[
        threshold_df["layer_key"]
        == "classifier"
    ].copy()

    total = len(
        classifier
    )

    rows = []

    # --------------------------------------------------------
    # Main manuscript statistic 1
    #
    # K <= 2 reaches 0.90
    # --------------------------------------------------------

    reached_090_k2 = (
        classifier["K_0.90"].notna()
        &
        (
            classifier["K_0.90"]
            <= 2
        )
    )

    n_090_k2 = int(
        reached_090_k2.sum()
    )

    rows.append({

        "statistic":
            "Classifier reaches 0.90 by K<=2",

        "threshold":
            0.90,

        "K_cutoff":
            2,

        "n_reached":
            n_090_k2,

        "n_total":
            total,

        "proportion":
            (
                n_090_k2 / total
                if total > 0
                else np.nan
            ),

        "percentage":
            (
                100 * n_090_k2 / total
                if total > 0
                else np.nan
            ),
    })

    # --------------------------------------------------------
    # Main manuscript statistic 2
    #
    # K <= 5 reaches 0.95
    # --------------------------------------------------------

    reached_095_k5 = (
        classifier["K_0.95"].notna()
        &
        (
            classifier["K_0.95"]
            <= 5
        )
    )

    n_095_k5 = int(
        reached_095_k5.sum()
    )

    rows.append({

        "statistic":
            "Classifier reaches 0.95 by K<=5",

        "threshold":
            0.95,

        "K_cutoff":
            5,

        "n_reached":
            n_095_k5,

        "n_total":
            total,

        "proportion":
            (
                n_095_k5 / total
                if total > 0
                else np.nan
            ),

        "percentage":
            (
                100 * n_095_k5 / total
                if total > 0
                else np.nan
            ),
    })

    return pd.DataFrame(
        rows
    )


# ============================================================
# Model lists for key manuscript statistics
#
# Useful for checking exactly which models satisfy/fail each
# condition.
# ============================================================

def make_key_model_lists(
    threshold_df,
):

    classifier = threshold_df[
        threshold_df["layer_key"]
        == "classifier"
    ].copy()

    rows = []

    conditions = [

        (
            "0.90_by_K2",
            "K_0.90",
            2,
        ),

        (
            "0.95_by_K5",
            "K_0.95",
            5,
        ),
    ]

    for (
        condition_name,
        column,
        cutoff,
    ) in conditions:

        for _, row in classifier.iterrows():

            k_value = row[
                column
            ]

            reached = (
                pd.notna(k_value)
                and
                k_value <= cutoff
            )

            rows.append({

                "condition":
                    condition_name,

                "model":
                    row["model"],

                "first_K":
                    k_value,

                "cutoff":
                    cutoff,

                "reached_by_cutoff":
                    reached,
            })

    return pd.DataFrame(
        rows
    )


# ============================================================
# Console report
# ============================================================

def print_report(
    threshold_df,
    layer_summary_df,
    classifier_summary_df,
):

    print("\n")
    print("=" * 76)
    print("SUMMARY")
    print("=" * 76)

    n_models = (
        threshold_df[
            "model"
        ].nunique()
    )

    print(
        f"\nModels successfully analyzed: "
        f"{n_models}"
    )

    print(
        f"Model-layer combinations: "
        f"{len(threshold_df)}"
    )

    # --------------------------------------------------------
    # Layer-wise summary
    # --------------------------------------------------------

    print("\n")
    print("-" * 76)
    print("LAYER-WISE THRESHOLD SUMMARY")
    print("-" * 76)

    display_columns = [

        "layer_key",
        "threshold",
        "n_models",
        "mean_K",
        "median_K",
        "min_K",
        "max_K",
    ]

    print(
        layer_summary_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Main classifier statistics
    # --------------------------------------------------------

    print("\n")
    print("-" * 76)
    print("KEY CLASSIFIER STATISTICS")
    print("-" * 76)

    for _, row in (
        classifier_summary_df.iterrows()
    ):

        print(
            f"\n{row['statistic']}"
        )

        print(
            f"  {int(row['n_reached'])}"
            f"/"
            f"{int(row['n_total'])}"
            f" models"
        )

        print(
            f"  {row['percentage']:.1f}%"
        )


# ============================================================
# Save Excel
# ============================================================

def save_results(
    threshold_df,
    layer_summary_df,
    cumulative_df,
    classifier_summary_df,
    key_model_lists_df,
    file_check_df,
):

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl",
    ) as writer:

        threshold_df.to_excel(
            writer,
            sheet_name="model_layer_thresholds",
            index=False,
        )

        layer_summary_df.to_excel(
            writer,
            sheet_name="layer_summary",
            index=False,
        )

        cumulative_df.to_excel(
            writer,
            sheet_name="cumulative_summary",
            index=False,
        )

        classifier_summary_df.to_excel(
            writer,
            sheet_name="classifier_key_stats",
            index=False,
        )

        key_model_lists_df.to_excel(
            writer,
            sheet_name="classifier_model_check",
            index=False,
        )

        file_check_df.to_excel(
            writer,
            sheet_name="file_check",
            index=False,
        )

    print("\n")
    print("=" * 76)
    print("OUTPUT")
    print("=" * 76)

    print(
        f"\nSaved:\n{OUTPUT_FILE}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    files = scan_files()

    if not files:

        raise RuntimeError(
            "No individual convergence Excel files found."
        )

    (
        threshold_df,
        file_check_df,
    ) = collect_threshold_data(
        files
    )

    if threshold_df.empty:

        raise RuntimeError(
            "No valid convergence data were collected."
        )

    layer_summary_df = (
        make_layer_summary(
            threshold_df
        )
    )

    cumulative_df = (
        make_cumulative_summary(
            threshold_df
        )
    )

    classifier_summary_df = (
        make_classifier_summary(
            threshold_df
        )
    )

    key_model_lists_df = (
        make_key_model_lists(
            threshold_df
        )
    )

    print_report(
        threshold_df,
        layer_summary_df,
        classifier_summary_df,
    )

    save_results(
        threshold_df,
        layer_summary_df,
        cumulative_df,
        classifier_summary_df,
        key_model_lists_df,
        file_check_df,
    )

    print("\n" + "=" * 76)
    print("DONE")
    print("=" * 76)


if __name__ == "__main__":
    main()