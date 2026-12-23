#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ1 Perturbation-Sampling Convergence Summary
=============================================

Purpose
-------
Scan all convergence Excel files in:

    <workspace>/rq1/fig1

and summarize PRF finite-sample convergence.

The script is designed for heterogeneous architectures. It DOES NOT use
layer_position to align layers across architectures. Instead, it uses:

    layer_key = early / middle / late / classifier

Expected core columns
---------------------
layer
type
perturbation_number
mean_cosine
layer_position
std
layer_key

Rows with type == PRF are treated as PRF convergence curves.
Rows with type == Random are treated as the random-direction baseline.

Outputs
-------
rq1_convergence_summary.xlsx

Sheets:
    1. all_data
       Cleaned data from all input files.

    2. key_points
       PRF convergence values at K = 1, 2, 5, 10, 15, 20, 25,
       together with the corresponding random baseline and PRF-random gap.

    3. thresholds
       Earliest observed K reaching cosine >= 0.90 and >= 0.95.

    4. overall_by_k
       Aggregate statistics over ALL model-layer combinations.

    5. layer_by_k
       Aggregate statistics grouped by layer_key.

    6. classifier_by_k
       Aggregate statistics for classifier only.

    7. model_summary
       Compact model-layer summary suitable for later paper analysis.

    8. file_check
       Diagnostic information for every scanned Excel file.

Notes
-----
- layer_position is retained for reference but NOT used for cross-model alignment.
- Different wording such as:
      Early block
      Embedding
      Early attention block
  does not affect analysis.
- Extra empty Excel columns do not affect analysis.
- Input filenames do not need to follow exactly the same naming convention.
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

INPUT_DIR = Path(
    legacy_path("rq1/fig1")
)

OUTPUT_FILE = INPUT_DIR / "rq1_convergence_summary.xlsx"

KEY_K = [1, 2, 5, 10, 15, 20, 25]

THRESHOLDS = [0.90, 0.95]

VALID_LAYER_KEYS = {
    "early",
    "middle",
    "late",
    "classifier",
}

# Output files beginning with these strings will not be re-read
IGNORE_PREFIXES = (
    "rq1_convergence_summary",
    "~$",
)


# ============================================================
# Helper functions
# ============================================================

def normalize_column_name(name):
    """
    Normalize Excel column names.
    """
    if name is None:
        return ""

    name = str(name).strip().lower()
    name = re.sub(r"\s+", "_", name)

    return name


def normalize_type(value):
    """
    Normalize type column.
    """
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    if value == "prf":
        return "PRF"

    if value in {
        "random",
        "random_baseline",
        "random baseline",
        "baseline",
    }:
        return "Random"

    return str(value).strip()


def normalize_layer_key(value):
    """
    Normalize layer_key.
    """
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    aliases = {
        "early": "early",
        "middle": "middle",
        "late": "late",
        "classifier": "classifier",
        "classification": "classifier",
        "classifer": "classifier",
        "fc": "classifier",
    }

    return aliases.get(value, value)


def infer_model_name(filename):
    """
    Generate a readable model identifier from filename.

    This is ONLY a label for reporting.
    Statistical analysis does not depend on it.

    Examples
    --------
    rq1_cifar10_resnet18_convergence.xlsx
        -> cifar10_resnet18

    rq1_agnews_gru_convergence.xlsx
        -> agnews_gru

    rq1_mnli_bert_convergence.xlsx
        -> mnli_bert
    """

    stem = Path(filename).stem

    name = stem

    # Remove common prefix
    name = re.sub(
        r"^rq1[_\-]*",
        "",
        name,
        flags=re.IGNORECASE,
    )

    # Remove common convergence suffix
    name = re.sub(
        r"[_\-]*convergence.*$",
        "",
        name,
        flags=re.IGNORECASE,
    )

    name = name.strip("_- ")

    if not name:
        name = stem

    return name


def safe_numeric(series):
    """
    Convert a pandas Series to numeric.
    Invalid entries become NaN.
    """
    return pd.to_numeric(
        series,
        errors="coerce",
    )


# ============================================================
# Read one Excel file
# ============================================================

def read_convergence_file(file_path):
    """
    Read and validate one convergence Excel file.

    Returns
    -------
    dataframe
    diagnostic dictionary
    """

    diagnostic = {
        "source_file": file_path.name,
        "model_name": infer_model_name(file_path.name),
        "status": "UNKNOWN",
        "rows_loaded": 0,
        "prf_rows": 0,
        "random_rows": 0,
        "layer_keys": "",
        "message": "",
    }

    try:

        # Read first sheet.
        # Current experiment files contain one convergence table per file.
        df = pd.read_excel(
            file_path,
            sheet_name=0,
        )

    except Exception as e:

        diagnostic["status"] = "READ_ERROR"
        diagnostic["message"] = str(e)

        return None, diagnostic

    # --------------------------------------------------------
    # Remove completely empty columns
    # --------------------------------------------------------

    df = df.dropna(
        axis=1,
        how="all",
    )

    # --------------------------------------------------------
    # Normalize column names
    # --------------------------------------------------------

    df.columns = [
        normalize_column_name(c)
        for c in df.columns
    ]

    required_columns = {
        "layer",
        "type",
        "perturbation_number",
        "mean_cosine",
        "layer_position",
        "std",
        "layer_key",
    }

    missing = sorted(
        required_columns - set(df.columns)
    )

    if missing:

        diagnostic["status"] = "MISSING_COLUMNS"
        diagnostic["message"] = (
            "Missing columns: "
            + ", ".join(missing)
        )

        return None, diagnostic

    # --------------------------------------------------------
    # Keep only required columns
    # --------------------------------------------------------

    df = df[
        [
            "layer",
            "type",
            "perturbation_number",
            "mean_cosine",
            "layer_position",
            "std",
            "layer_key",
        ]
    ].copy()

    # --------------------------------------------------------
    # Normalize values
    # --------------------------------------------------------

    df["type"] = df["type"].apply(
        normalize_type
    )

    df["layer_key"] = df["layer_key"].apply(
        normalize_layer_key
    )

    df["perturbation_number"] = safe_numeric(
        df["perturbation_number"]
    )

    df["mean_cosine"] = safe_numeric(
        df["mean_cosine"]
    )

    df["std"] = safe_numeric(
        df["std"]
    )

    # Remove rows without core numerical information
    df = df.dropna(
        subset=[
            "perturbation_number",
            "mean_cosine",
        ]
    )

    df["perturbation_number"] = (
        df["perturbation_number"]
        .astype(int)
    )

    # --------------------------------------------------------
    # Add metadata
    # --------------------------------------------------------

    model_name = infer_model_name(
        file_path.name
    )

    df.insert(
        0,
        "source_file",
        file_path.name,
    )

    df.insert(
        1,
        "model_name",
        model_name,
    )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    prf_df = df[
        df["type"] == "PRF"
    ]

    random_df = df[
        df["type"] == "Random"
    ]

    layer_keys = sorted(
        set(
            prf_df["layer_key"]
            .dropna()
            .astype(str)
        )
    )

    diagnostic["rows_loaded"] = len(df)
    diagnostic["prf_rows"] = len(prf_df)
    diagnostic["random_rows"] = len(random_df)
    diagnostic["layer_keys"] = ", ".join(layer_keys)

    unknown_layers = [
        x
        for x in layer_keys
        if x not in VALID_LAYER_KEYS
    ]

    messages = []

    if len(prf_df) == 0:
        messages.append(
            "No PRF rows found."
        )

    if len(random_df) == 0:
        messages.append(
            "No Random rows found."
        )

    if unknown_layers:
        messages.append(
            "Unknown layer_key: "
            + ", ".join(unknown_layers)
        )

    if messages:

        diagnostic["status"] = "WARNING"
        diagnostic["message"] = " ".join(messages)

    else:

        diagnostic["status"] = "OK"
        diagnostic["message"] = ""

    return df, diagnostic


# ============================================================
# Random baseline lookup
# ============================================================

def build_random_lookup(all_data):
    """
    Build random baseline lookup:

        model_name + K -> random mean_cosine

    Random baseline normally has one row per K in each file.
    If duplicate rows exist, their mean is used.
    """

    random_df = all_data[
        all_data["type"] == "Random"
    ].copy()

    if random_df.empty:

        return pd.DataFrame(
            columns=[
                "model_name",
                "perturbation_number",
                "random_mean_cosine",
                "random_std",
            ]
        )

    result = (
        random_df
        .groupby(
            [
                "model_name",
                "perturbation_number",
            ],
            as_index=False,
        )
        .agg(
            random_mean_cosine=(
                "mean_cosine",
                "mean",
            ),
            random_std=(
                "std",
                "mean",
            ),
        )
    )

    return result


# ============================================================
# Key convergence points
# ============================================================

def build_key_points(all_data):
    """
    Build one row per model-layer-K.

    Includes:
        PRF mean cosine
        PRF std
        Random mean cosine
        Random std
        PRF-random gap
    """

    prf = all_data[
        all_data["type"] == "PRF"
    ].copy()

    prf = prf[
        prf["layer_key"].isin(
            VALID_LAYER_KEYS
        )
    ].copy()

    prf = prf[
        prf["perturbation_number"].isin(
            KEY_K
        )
    ].copy()

    # Aggregate duplicates defensively
    prf_grouped = (
        prf
        .groupby(
            [
                "source_file",
                "model_name",
                "layer_key",
                "layer_position",
                "layer",
                "perturbation_number",
            ],
            as_index=False,
        )
        .agg(
            prf_mean_cosine=(
                "mean_cosine",
                "mean",
            ),
            prf_std=(
                "std",
                "mean",
            ),
        )
    )

    random_lookup = build_random_lookup(
        all_data
    )

    result = prf_grouped.merge(
        random_lookup,
        on=[
            "model_name",
            "perturbation_number",
        ],
        how="left",
    )

    result["prf_random_gap"] = (
        result["prf_mean_cosine"]
        - result["random_mean_cosine"]
    )

    result = result.sort_values(
        [
            "model_name",
            "layer_key",
            "perturbation_number",
        ]
    )

    return result


# ============================================================
# Threshold analysis
# ============================================================

def first_k_reaching_threshold(
    group,
    threshold,
):
    """
    Earliest observed perturbation number where
    mean_cosine >= threshold.

    Important:
    We only use actually measured K values.
    No interpolation is performed.
    """

    temp = (
        group
        .sort_values(
            "perturbation_number"
        )
    )

    reached = temp[
        temp["mean_cosine"] >= threshold
    ]

    if reached.empty:
        return np.nan

    return int(
        reached.iloc[0][
            "perturbation_number"
        ]
    )


def build_threshold_table(all_data):
    """
    Calculate K_0.90 and K_0.95 for every model-layer.

    Also calculate corresponding threshold K for the
    model-specific random baseline.
    """

    prf = all_data[
        all_data["type"] == "PRF"
    ].copy()

    prf = prf[
        prf["layer_key"].isin(
            VALID_LAYER_KEYS
        )
    ].copy()

    records = []

    group_columns = [
        "source_file",
        "model_name",
        "layer_key",
        "layer_position",
        "layer",
    ]

    for keys, group in prf.groupby(
        group_columns,
        dropna=False,
    ):

        (
            source_file,
            model_name,
            layer_key,
            layer_position,
            layer,
        ) = keys

        record = {
            "source_file": source_file,
            "model_name": model_name,
            "layer_key": layer_key,
            "layer_position": layer_position,
            "layer": layer,
        }

        for threshold in THRESHOLDS:

            column_name = (
                f"prf_K_{threshold:.2f}"
                .replace(".", "_")
            )

            record[column_name] = (
                first_k_reaching_threshold(
                    group,
                    threshold,
                )
            )

        # ----------------------------------------------
        # Random baseline for this model
        # ----------------------------------------------

        random_group = all_data[
            (
                all_data["model_name"]
                == model_name
            )
            &
            (
                all_data["type"]
                == "Random"
            )
        ]

        for threshold in THRESHOLDS:

            column_name = (
                f"random_K_{threshold:.2f}"
                .replace(".", "_")
            )

            if random_group.empty:

                record[column_name] = np.nan

            else:

                record[column_name] = (
                    first_k_reaching_threshold(
                        random_group,
                        threshold,
                    )
                )

        records.append(record)

    result = pd.DataFrame(records)

    if not result.empty:

        result = result.sort_values(
            [
                "model_name",
                "layer_key",
            ]
        )

    return result


# ============================================================
# Aggregate statistics
# ============================================================

def aggregate_by_k(
    key_points,
    group_columns,
):
    """
    Generic aggregate statistics.

    Calculates:
        N
        mean
        median
        std
        min
        max

    for PRF and PRF-random gap.
    """

    result = (
        key_points
        .groupby(
            group_columns,
            as_index=False,
        )
        .agg(
            n=(
                "prf_mean_cosine",
                "count",
            ),

            prf_mean=(
                "prf_mean_cosine",
                "mean",
            ),

            prf_median=(
                "prf_mean_cosine",
                "median",
            ),

            prf_std_across_models=(
                "prf_mean_cosine",
                "std",
            ),

            prf_min=(
                "prf_mean_cosine",
                "min",
            ),

            prf_max=(
                "prf_mean_cosine",
                "max",
            ),

            random_mean=(
                "random_mean_cosine",
                "mean",
            ),

            random_median=(
                "random_mean_cosine",
                "median",
            ),

            gap_mean=(
                "prf_random_gap",
                "mean",
            ),

            gap_median=(
                "prf_random_gap",
                "median",
            ),

            gap_std=(
                "prf_random_gap",
                "std",
            ),

            gap_min=(
                "prf_random_gap",
                "min",
            ),

            gap_max=(
                "prf_random_gap",
                "max",
            ),
        )
    )

    return result


# ============================================================
# Compact model-layer summary
# ============================================================

def get_value_at_k(
    group,
    column,
    k,
):
    """
    Get one value at a specified K.
    """
    temp = group[
        group["perturbation_number"] == k
    ]

    if temp.empty:
        return np.nan

    return temp.iloc[0][column]


def build_model_summary(
    key_points,
    thresholds,
):
    """
    Wide-format model-layer summary.

    One row:
        one model + one layer_key

    Columns include:
        C1, C2, C5, C10, C15, C20, C25
        random values
        gaps
        threshold K
    """

    records = []

    group_cols = [
        "source_file",
        "model_name",
        "layer_key",
        "layer_position",
        "layer",
    ]

    for keys, group in key_points.groupby(
        group_cols,
        dropna=False,
    ):

        (
            source_file,
            model_name,
            layer_key,
            layer_position,
            layer,
        ) = keys

        record = {
            "source_file": source_file,
            "model_name": model_name,
            "layer_key": layer_key,
            "layer_position": layer_position,
            "layer": layer,
        }

        for k in KEY_K:

            record[f"PRF_C{k}"] = (
                get_value_at_k(
                    group,
                    "prf_mean_cosine",
                    k,
                )
            )

            record[f"Random_C{k}"] = (
                get_value_at_k(
                    group,
                    "random_mean_cosine",
                    k,
                )
            )

            record[f"Gap_C{k}"] = (
                get_value_at_k(
                    group,
                    "prf_random_gap",
                    k,
                )
            )

        records.append(record)

    result = pd.DataFrame(records)

    # Merge threshold information
    if (
        not result.empty
        and not thresholds.empty
    ):

        threshold_cols = [
            "source_file",
            "model_name",
            "layer_key",
            "prf_K_0_90",
            "prf_K_0_95",
            "random_K_0_90",
            "random_K_0_95",
        ]

        available_cols = [
            c
            for c in threshold_cols
            if c in thresholds.columns
        ]

        result = result.merge(
            thresholds[available_cols],
            on=[
                "source_file",
                "model_name",
                "layer_key",
            ],
            how="left",
        )

    if not result.empty:

        # Fixed logical layer order
        layer_order = {
            "early": 0,
            "middle": 1,
            "late": 2,
            "classifier": 3,
        }

        result["_layer_order"] = (
            result["layer_key"]
            .map(layer_order)
        )

        result = (
            result
            .sort_values(
                [
                    "model_name",
                    "_layer_order",
                ]
            )
            .drop(
                columns="_layer_order"
            )
        )

    return result


# ============================================================
# Excel formatting
# ============================================================

def format_excel_sheet(
    writer,
    sheet_name,
    dataframe,
):
    """
    Apply simple readable formatting using openpyxl through
    pandas ExcelWriter.
    """

    workbook = writer.book
    worksheet = writer.sheets[sheet_name]

    from openpyxl.styles import (
        Font,
        PatternFill,
        Alignment,
        Border,
        Side,
    )

    header_fill = PatternFill(
        "solid",
        fgColor="D9EAF7",
    )

    header_font = Font(
        bold=True,
    )

    thin_gray = Side(
        style="thin",
        color="D9D9D9",
    )

    # Header
    for cell in worksheet[1]:

        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
        )

        cell.border = Border(
            bottom=thin_gray,
        )

    worksheet.freeze_panes = "A2"

    # Autofilter
    worksheet.auto_filter.ref = (
        worksheet.dimensions
    )

    # Column widths
    for column_cells in worksheet.columns:

        column_letter = (
            column_cells[0].column_letter
        )

        max_length = 0

        for cell in column_cells:

            value = cell.value

            if value is None:
                continue

            value_length = len(str(value))

            if value_length > max_length:
                max_length = value_length

        width = min(
            max(max_length + 2, 10),
            42,
        )

        worksheet.column_dimensions[
            column_letter
        ].width = width

    # Number formatting
    for row in worksheet.iter_rows(
        min_row=2
    ):

        for cell in row:

            if isinstance(
                cell.value,
                float,
            ):

                cell.number_format = "0.0000"


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 80)
    print("RQ1 CONVERGENCE SUMMARY")
    print("=" * 80)

    print(f"Input directory : {INPUT_DIR}")
    print(f"Output file     : {OUTPUT_FILE}")
    print()

    if not INPUT_DIR.exists():

        print(
            "[ERROR] Input directory does not exist:"
        )
        print(INPUT_DIR)

        sys.exit(1)

    # --------------------------------------------------------
    # Find all Excel files
    # --------------------------------------------------------

    excel_files = []

    for file_path in sorted(
        INPUT_DIR.glob("*.xlsx")
    ):

        if any(
            file_path.name.startswith(prefix)
            for prefix in IGNORE_PREFIXES
        ):
            continue

        excel_files.append(file_path)

    if not excel_files:

        print(
            "[ERROR] No .xlsx files found."
        )

        sys.exit(1)

    print(
        f"Found {len(excel_files)} Excel files."
    )
    print()

    # --------------------------------------------------------
    # Read all files
    # --------------------------------------------------------

    all_frames = []
    diagnostics = []

    for i, file_path in enumerate(
        excel_files,
        start=1,
    ):

        print(
            f"[{i:02d}/{len(excel_files):02d}] "
            f"{file_path.name}"
        )

        df, diagnostic = (
            read_convergence_file(
                file_path
            )
        )

        diagnostics.append(
            diagnostic
        )

        print(
            f"    status      : "
            f"{diagnostic['status']}"
        )

        if diagnostic["message"]:

            print(
                f"    message     : "
                f"{diagnostic['message']}"
            )

        if df is not None:

            all_frames.append(df)

            print(
                f"    rows        : "
                f"{len(df)}"
            )

            print(
                f"    PRF rows    : "
                f"{diagnostic['prf_rows']}"
            )

            print(
                f"    Random rows : "
                f"{diagnostic['random_rows']}"
            )

            print(
                f"    layer keys  : "
                f"{diagnostic['layer_keys']}"
            )

        print()

    diagnostics_df = pd.DataFrame(
        diagnostics
    )

    if not all_frames:

        print(
            "[ERROR] No valid convergence "
            "tables were loaded."
        )

        diagnostics_df.to_excel(
            INPUT_DIR / "rq1_convergence_file_errors.xlsx",
            index=False,
        )

        sys.exit(1)

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    all_data = pd.concat(
        all_frames,
        ignore_index=True,
    )

    print("-" * 80)
    print("Combined data")
    print("-" * 80)

    print(
        f"Total rows        : {len(all_data)}"
    )

    print(
        f"Models/files      : "
        f"{all_data['model_name'].nunique()}"
    )

    print(
        f"PRF rows          : "
        f"{(all_data['type'] == 'PRF').sum()}"
    )

    print(
        f"Random rows       : "
        f"{(all_data['type'] == 'Random').sum()}"
    )

    print()

    # --------------------------------------------------------
    # Build summaries
    # --------------------------------------------------------

    key_points = build_key_points(
        all_data
    )

    thresholds = build_threshold_table(
        all_data
    )

    overall_by_k = aggregate_by_k(
        key_points,
        [
            "perturbation_number",
        ],
    )

    layer_by_k = aggregate_by_k(
        key_points,
        [
            "layer_key",
            "perturbation_number",
        ],
    )

    classifier_points = key_points[
        key_points["layer_key"]
        == "classifier"
    ].copy()

    if not classifier_points.empty:

        classifier_by_k = aggregate_by_k(
            classifier_points,
            [
                "perturbation_number",
            ],
        )

    else:

        classifier_by_k = pd.DataFrame()

    model_summary = build_model_summary(
        key_points,
        thresholds,
    )

    # --------------------------------------------------------
    # Additional threshold aggregate
    # --------------------------------------------------------

    threshold_summary_records = []

    if not thresholds.empty:

        for layer_key in [
            "ALL",
            "early",
            "middle",
            "late",
            "classifier",
        ]:

            if layer_key == "ALL":

                temp = thresholds.copy()

            else:

                temp = thresholds[
                    thresholds["layer_key"]
                    == layer_key
                ].copy()

            if temp.empty:
                continue

            record = {
                "layer_key": layer_key,
                "n": len(temp),
            }

            for col in [
                "prf_K_0_90",
                "prf_K_0_95",
                "random_K_0_90",
                "random_K_0_95",
            ]:

                if col not in temp.columns:
                    continue

                values = pd.to_numeric(
                    temp[col],
                    errors="coerce",
                )

                record[
                    f"{col}_mean"
                ] = values.mean()

                record[
                    f"{col}_median"
                ] = values.median()

                record[
                    f"{col}_min"
                ] = values.min()

                record[
                    f"{col}_max"
                ] = values.max()

            threshold_summary_records.append(
                record
            )

    threshold_summary = pd.DataFrame(
        threshold_summary_records
    )

    # --------------------------------------------------------
    # Sort all_data
    # --------------------------------------------------------

    layer_order = {
        "early": 0,
        "middle": 1,
        "late": 2,
        "classifier": 3,
        "random": 4,
    }

    all_data["_layer_order"] = (
        all_data["layer_key"]
        .map(layer_order)
        .fillna(99)
    )

    all_data = (
        all_data
        .sort_values(
            [
                "model_name",
                "_layer_order",
                "type",
                "perturbation_number",
            ]
        )
        .drop(
            columns="_layer_order"
        )
    )

    # --------------------------------------------------------
    # Save Excel
    # --------------------------------------------------------

    print("-" * 80)
    print("Writing summary workbook...")
    print("-" * 80)

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl",
    ) as writer:

        all_data.to_excel(
            writer,
            sheet_name="all_data",
            index=False,
        )

        key_points.to_excel(
            writer,
            sheet_name="key_points",
            index=False,
        )

        thresholds.to_excel(
            writer,
            sheet_name="thresholds",
            index=False,
        )

        overall_by_k.to_excel(
            writer,
            sheet_name="overall_by_k",
            index=False,
        )

        layer_by_k.to_excel(
            writer,
            sheet_name="layer_by_k",
            index=False,
        )

        classifier_by_k.to_excel(
            writer,
            sheet_name="classifier_by_k",
            index=False,
        )

        model_summary.to_excel(
            writer,
            sheet_name="model_summary",
            index=False,
        )

        threshold_summary.to_excel(
            writer,
            sheet_name="threshold_summary",
            index=False,
        )

        diagnostics_df.to_excel(
            writer,
            sheet_name="file_check",
            index=False,
        )

        # Formatting
        sheet_dataframes = {
            "all_data": all_data,
            "key_points": key_points,
            "thresholds": thresholds,
            "overall_by_k": overall_by_k,
            "layer_by_k": layer_by_k,
            "classifier_by_k": classifier_by_k,
            "model_summary": model_summary,
            "threshold_summary": threshold_summary,
            "file_check": diagnostics_df,
        }

        for (
            sheet_name,
            dataframe,
        ) in sheet_dataframes.items():

            format_excel_sheet(
                writer,
                sheet_name,
                dataframe,
            )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)

    print(
        f"Output saved to:\n{OUTPUT_FILE}"
    )

    print()

    # File diagnostics
    status_counts = (
        diagnostics_df["status"]
        .value_counts()
    )

    print("File check:")

    for status, count in status_counts.items():

        print(
            f"    {status:<18} {count}"
        )

    print()

    # Overall convergence
    print(
        "Overall PRF convergence "
        "(all model-layer combinations):"
    )

    if not overall_by_k.empty:

        display_cols = [
            "perturbation_number",
            "n",
            "prf_mean",
            "prf_median",
            "random_mean",
            "gap_mean",
        ]

        print(
            overall_by_k[
                display_cols
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    print()

    # Classifier convergence
    print(
        "Classifier-only convergence:"
    )

    if not classifier_by_k.empty:

        display_cols = [
            "perturbation_number",
            "n",
            "prf_mean",
            "prf_median",
            "random_mean",
            "gap_mean",
        ]

        print(
            classifier_by_k[
                display_cols
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    else:

        print(
            "    No classifier data found."
        )

    print()

    # Threshold summary
    print(
        "Threshold summary:"
    )

    if not threshold_summary.empty:

        print(
            threshold_summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.2f}",
            )
        )

    print()

    print(
        "Please inspect the 'file_check' sheet first. "
        "All input files should ideally have status = OK."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()