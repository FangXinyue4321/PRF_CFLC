#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ1 NLP - Perturbation Strength Robustness Analysis
Crash-safe incremental version.

Purpose
-------
For exactly four NLP models and their four configured layers:

1. Estimate PRFs under multiple weight-ablation strengths.
2. Compute ILC under each perturbation strength.
3. Compute cross-strength CFLC.

Exactly four models are used:

    AG News:
        LSTM   model1/final.pth
        GRU    model1/final.pth

    MNLI:
        BERT   model1/final_model/
        ALBERT model1/final_model/

Crash-safe behavior
-------------------
1. Original unperturbed predictions are cached once per model.
2. Every Monte Carlo PRF run is cached immediately:
       model × layer × zero_rate × run
3. Restarting the script:
       - reuses cached runs;
       - computes only missing runs;
       - skips ILC rows already present in Excel;
       - avoids duplicate summary rows;
       - replaces existing CFLC sheets instead of duplicating them.
4. ILC is written immediately after all M runs for one
   model × layer × zero_rate are available.
5. Cross-strength CFLC is produced as soon as all five strengths
   for one model × layer are available.

Important
---------
- model1 only
- final checkpoint only
- no snapshot scanning
- no model2/model3
- no ILS
- no NUM_CROSS_SAMPLE_PAIRS
- layers are always read from configs/layer_config.py
"""
from project_paths import legacy_path, input_root, runtime_root

import gc
import os
import re
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from models.loader import load_model_from_path
from analysis.inference import inference

from perturbation.weight_perturbation import (
    apply_weight_ablation,
    restore_weight,
)

from configs.perturbation_config import (
    K,
    M,
)

from configs.layer_config import (
    LAYERS,
)


# ============================================================
# Device
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Experiment configuration
# ============================================================

EXPERIMENTS = [

    {
        "dataset":
            "agnews",

        "architecture":
            "lstm",

        "checkpoint":
            legacy_path('saved_models/agnews/lstm/model1/final.pth'),

        "split":
            "test",
    },

    {
        "dataset":
            "agnews",

        "architecture":
            "gru",

        "checkpoint":
            legacy_path('saved_models/agnews/gru/model1/final.pth'),

        "split":
            "test",
    },

    {
        "dataset":
            "mnli",

        "architecture":
            "bert",

        "checkpoint":
            legacy_path('saved_models/mnli/bert_base_uncased/model1/final_model'),

        "split":
            "validation_matched",
    },

    {
        "dataset":
            "mnli",

        "architecture":
            "albert",

        "checkpoint":
            legacy_path('saved_models/mnli/albert_base_v2/model1/final_model'),

        "split":
            "validation_matched",
    },
]


ZERO_RATES = [
    0.03,
    0.04,
    0.05,
    0.06,
    0.07,
]


# ============================================================
# Save paths
# ============================================================

SAVE_ROOT = Path(
    os.path.join(os.environ["PRF_RQ1_OUTPUT_ROOT"], 'nlp_strength')
)

SAVE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


ILC_PATH = (
    SAVE_ROOT
    / "strength_ilc.xlsx"
)


SUMMARY_PATH = (
    SAVE_ROOT
    / "strength_summary.xlsx"
)


CFLC_DIR = (
    SAVE_ROOT
    / "cross_strength_cflc"
)

CFLC_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


CACHE_ROOT = (
    SAVE_ROOT
    / "cache"
)

CACHE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Helpers
# ============================================================

def safe_name(
    text,
):

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(text),
    )


def strength_tag(
    zero_rate,
):

    return (
        f"{float(zero_rate):.6f}"
        .replace(
            ".",
            "p",
        )
    )


def experiment_signature():
    """
    Cache separation based on K and M.
    ZERO_RATES are represented in each subdirectory.
    """

    return (
        f"K{int(K)}_"
        f"M{int(M)}"
    )


def model_cache_dir(
    dataset,
    architecture,
):

    path = (
        CACHE_ROOT
        / experiment_signature()
        / (
            f"{dataset}_"
            f"{architecture}_"
            f"model1_final"
        )
    )

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def layer_cache_dir(
    dataset,
    architecture,
    layer_key,
    layer_name,
):

    path = (
        model_cache_dir(
            dataset,
            architecture,
        )
        / (
            f"{layer_key}__"
            f"{safe_name(layer_name)}"
        )
    )

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


def strength_cache_dir(
    dataset,
    architecture,
    layer_key,
    layer_name,
    zero_rate,
):

    path = (
        layer_cache_dir(
            dataset,
            architecture,
            layer_key,
            layer_name,
        )
        / (
            "zero_"
            + strength_tag(
                zero_rate
            )
        )
    )

    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path


# ============================================================
# Dataset loader
# ============================================================

def build_loader(
    exp,
):

    dataset = exp[
        "dataset"
    ]

    split = exp[
        "split"
    ]


    if dataset == "agnews":

        from datasets.agnews import (
            get_dataloader,
        )

        return get_dataloader(
            split=split,
            shuffle=False,
        )


    if dataset == "mnli":

        from datasets.mnli import (
            get_dataloader,
        )

        return get_dataloader(
            split=split,
            tokenizer_path=exp[
                "checkpoint"
            ],
            shuffle=False,
        )


    raise ValueError(
        f"Unsupported NLP dataset: {dataset}"
    )


# ============================================================
# Cosine similarity
# ============================================================

def cosine_similarity_batch(
    A,
    B,
):

    dot = np.sum(
        A * B,
        axis=1,
    )


    na = np.linalg.norm(
        A,
        axis=1,
    )


    nb = np.linalg.norm(
        B,
        axis=1,
    )


    return dot / (
        na * nb
        + 1e-12
    )


# ============================================================
# ILC
# ============================================================

def compute_ilc(
    all_prfs,
):

    """
    all_prfs:
        (M, N, C)

    Compare the PRF of the same sample
    across independent Monte Carlo runs.
    """

    values = []


    for a, b in combinations(
        range(
            all_prfs.shape[0]
        ),
        2,
    ):

        cos = cosine_similarity_batch(
            all_prfs[a],
            all_prfs[b],
        )


        values.append(
            cos
        )


    values = np.concatenate(
        values,
        axis=0,
    )


    return {
        "mean":
            float(
                np.mean(values)
            ),

        "std":
            float(
                np.std(values)
            ),

        "n":
            int(
                values.size
            ),
    }


# ============================================================
# Excel read/write helpers
# ============================================================

def read_excel_or_empty(
    path,
):

    path = Path(
        path
    )


    if not path.exists():

        return pd.DataFrame()


    return pd.read_excel(
        path
    )


def atomic_write_excel(
    path,
    df,
):

    path = Path(
        path
    )


    temp_path = (
        path.parent
        / (
            path.stem
            + ".tmp"
            + path.suffix
        )
    )


    df.to_excel(
        temp_path,
        index=False,
    )


    temp_path.replace(
        path
    )


def append_or_replace_row(
    path,
    record,
    identity_columns,
):
    """
    Add one result row while preventing duplicates.

    If an exact identity already exists, it is replaced by
    the newly computed record.
    """

    old_df = read_excel_or_empty(
        path
    )


    new_df = pd.DataFrame(
        [record]
    )


    if old_df.empty:

        atomic_write_excel(
            path,
            new_df,
        )

        return


    mask = pd.Series(
        True,
        index=old_df.index,
        dtype=bool,
    )


    for column in identity_columns:

        if column not in old_df.columns:

            mask &= False
            continue


        target = record[
            column
        ]


        if column == "zero_rate":

            mask &= np.isclose(
                pd.to_numeric(
                    old_df[column],
                    errors="coerce",
                ),
                float(target),
                equal_nan=False,
            )


        elif column in {
            "K",
            "M",
        }:

            mask &= (
                pd.to_numeric(
                    old_df[column],
                    errors="coerce",
                )
                == int(target)
            )


        else:

            mask &= (
                old_df[
                    column
                ].astype(str)
                == str(target)
            )


    old_df = old_df.loc[
        ~mask
    ].copy()


    df = pd.concat(
        [
            old_df,
            new_df,
        ],
        ignore_index=True,
    )


    atomic_write_excel(
        path,
        df,
    )


# ============================================================
# Already-finished checks
# ============================================================

def ilc_already_finished(
    dataset,
    model_name,
    architecture,
    layer_key,
    layer_name,
    zero_rate,
):

    df = read_excel_or_empty(
        ILC_PATH
    )


    if df.empty:

        return False


    required = {
        "dataset",
        "model",
        "architecture",
        "layer_key",
        "layer",
        "zero_rate",
        "K",
        "M",
    }


    if not required.issubset(
        set(
            df.columns
        )
    ):

        return False


    mask = (
        (df["dataset"].astype(str) == str(dataset))
        &
        (df["model"].astype(str) == str(model_name))
        &
        (df["architecture"].astype(str) == str(architecture))
        &
        (df["layer_key"].astype(str) == str(layer_key))
        &
        (df["layer"].astype(str) == str(layer_name))
        &
        np.isclose(
            pd.to_numeric(
                df["zero_rate"],
                errors="coerce",
            ),
            float(zero_rate),
            equal_nan=False,
        )
        &
        (
            pd.to_numeric(
                df["K"],
                errors="coerce",
            )
            == int(K)
        )
        &
        (
            pd.to_numeric(
                df["M"],
                errors="coerce",
            )
            == int(M)
        )
    )


    return bool(
        mask.any()
    )


def summary_already_finished(
    dataset,
    model_name,
    architecture,
    layer_key,
    layer_name,
):

    df = read_excel_or_empty(
        SUMMARY_PATH
    )


    if df.empty:

        return False


    required = {
        "dataset",
        "model",
        "architecture",
        "layer_key",
        "layer",
        "K",
        "M",
    }


    if not required.issubset(
        set(
            df.columns
        )
    ):

        return False


    mask = (
        (df["dataset"].astype(str) == str(dataset))
        &
        (df["model"].astype(str) == str(model_name))
        &
        (df["architecture"].astype(str) == str(architecture))
        &
        (df["layer_key"].astype(str) == str(layer_key))
        &
        (df["layer"].astype(str) == str(layer_name))
        &
        (
            pd.to_numeric(
                df["K"],
                errors="coerce",
            )
            == int(K)
        )
        &
        (
            pd.to_numeric(
                df["M"],
                errors="coerce",
            )
            == int(M)
        )
    )


    return bool(
        mask.any()
    )


# ============================================================
# Layer validation
# ============================================================

def verify_layer_names(
    model,
    architecture,
):

    if architecture not in LAYERS:

        raise ValueError(
            f"No layer configuration for "
            f"{architecture}"
        )


    parameter_names = {
        name
        for name, _
        in model.named_parameters()
    }


    for key in [
        "early",
        "middle",
        "late",
        "classifier",
    ]:

        if key not in LAYERS[
            architecture
        ]:

            raise ValueError(
                f"{architecture} missing layer key: "
                f"{key}"
            )


        target = (
            LAYERS[
                architecture
            ][
                key
            ][
                "parameter"
            ]
        )


        if target not in parameter_names:

            raise ValueError(
                "\nLayer config mismatch.\n"
                f"Architecture: {architecture}\n"
                f"Layer key   : {key}\n"
                f"Missing parameter: {target}\n"
            )


# ============================================================
# Original prediction cache
# ============================================================

def get_original_probs(
    model,
    loader,
    dataset,
    architecture,
):

    cache_dir = model_cache_dir(
        dataset,
        architecture,
    )


    probs_path = (
        cache_dir
        / "original_probs.npy"
    )


    if probs_path.exists():

        print(
            "Loading cached original predictions:",
            probs_path,
        )


        return np.load(
            probs_path
        )


    print(
        "\nComputing original "
        "predictions once..."
    )


    original_probs = inference(
        model,
        loader,
        DEVICE,
    ).astype(
        np.float32
    )


    temp_path = (
        cache_dir
        / "original_probs.tmp.npy"
    )


    np.save(
        temp_path,
        original_probs,
    )


    temp_path.replace(
        probs_path
    )


    print(
        "Original probability shape:",
        original_probs.shape,
    )


    print(
        "Cached original predictions:",
        probs_path,
    )


    return original_probs


# ============================================================
# Estimate one PRF run
# ============================================================

def estimate_prf_from_original(
    model,
    loader,
    param_name,
    original_probs,
    k_count,
    zero_rate,
):

    """
    Estimate one PRF direction using k_count perturbations.

    This function produces exactly one Monte Carlo run.
    """

    response_sum = np.zeros_like(
        original_probs,
        dtype=np.float32,
    )


    for k in range(
        k_count
    ):

        print(
            f"      Perturbation "
            f"{k + 1}/{k_count}",
            end="\r",
        )


        backup = (
            apply_weight_ablation(
                model,
                param_name,
                zero_rate,
            )
        )


        try:

            probs = inference(
                model,
                loader,
                DEVICE,
            )


        finally:

            restore_weight(
                model,
                param_name,
                backup,
            )


        response_sum += (
            probs
            - original_probs
        )


    print()


    direction = (
        response_sum
        / k_count
    )


    norm = np.linalg.norm(
        direction,
        axis=1,
        keepdims=True,
    )


    direction = (
        direction
        / (
            norm
            + 1e-12
        )
    )


    direction = direction.astype(
        np.float32
    )


    del response_sum

    gc.collect()


    return direction


# ============================================================
# PRF per-run cache
# ============================================================

def get_or_compute_prf_run(
    model,
    loader,
    dataset,
    architecture,
    layer_key,
    layer_name,
    original_probs,
    zero_rate,
    run_index,
):

    cache_dir = strength_cache_dir(
        dataset=dataset,
        architecture=architecture,
        layer_key=layer_key,
        layer_name=layer_name,
        zero_rate=zero_rate,
    )


    run_path = (
        cache_dir
        / f"run_{run_index + 1:02d}.npy"
    )


    if run_path.exists():

        print(
            f"    Run "
            f"{run_index + 1}/{M}: "
            "load cached PRF"
        )


        prf = np.load(
            run_path
        )


        if (
            prf.shape
            != original_probs.shape
        ):

            raise ValueError(
                "\nCached PRF shape mismatch.\n"
                f"Cache file: {run_path}\n"
                f"Cached shape: {prf.shape}\n"
                f"Expected shape: "
                f"{original_probs.shape}\n"
                "Delete this cache file and rerun."
            )


        return prf


    print(
        f"    Run "
        f"{run_index + 1}/{M}"
    )


    prf = (
        estimate_prf_from_original(
            model=model,
            loader=loader,
            param_name=layer_name,
            original_probs=original_probs,
            k_count=K,
            zero_rate=zero_rate,
        )
    )


    temp_path = (
        cache_dir
        / f"run_{run_index + 1:02d}.tmp.npy"
    )


    np.save(
        temp_path,
        prf,
    )


    temp_path.replace(
        run_path
    )


    print(
        "    Cached PRF run:",
        run_path,
    )


    return prf


# ============================================================
# Save cross-strength matrix
# ============================================================

def build_cross_strength_matrix(
    zero_rates,
    strength_prfs,
):

    matrix = np.zeros(
        (
            len(zero_rates),
            len(zero_rates),
        ),
        dtype=np.float32,
    )


    for i, rate_a in enumerate(
        zero_rates
    ):

        for j, rate_b in enumerate(
            zero_rates
        ):

            if i == j:

                matrix[
                    i,
                    j
                ] = 1.0

                continue


            prf_a = (
                strength_prfs[
                    rate_a
                ]
            )


            prf_b = (
                strength_prfs[
                    rate_b
                ]
            )


            cos = cosine_similarity_batch(
                prf_a,
                prf_b,
            )


            matrix[
                i,
                j
            ] = float(
                np.mean(
                    cos
                )
            )


    return matrix


def save_cross_strength_matrix(
    model_name,
    layer_key,
    zero_rates,
    matrix,
):

    df = pd.DataFrame(
        matrix,
        index=[
            f"{r:.2f}"
            for r in zero_rates
        ],
        columns=[
            f"{r:.2f}"
            for r in zero_rates
        ],
    )


    file_path = (
        CFLC_DIR
        / f"{model_name}.xlsx"
    )


    if file_path.exists():

        with pd.ExcelWriter(
            file_path,
            engine="openpyxl",
            mode="a",
            if_sheet_exists="replace",
        ) as writer:

            df.to_excel(
                writer,
                sheet_name=layer_key,
            )


    else:

        with pd.ExcelWriter(
            file_path,
            engine="openpyxl",
        ) as writer:

            df.to_excel(
                writer,
                sheet_name=layer_key,
            )


# ============================================================
# CFLC helper
# ============================================================

def compute_pairwise_cflc_from_matrix(
    matrix,
):

    values = []


    for i in range(
        matrix.shape[0]
    ):

        for j in range(
            i + 1,
            matrix.shape[1],
        ):

            values.append(
                float(
                    matrix[
                        i,
                        j
                    ]
                )
            )


    return np.asarray(
        values,
        dtype=np.float32,
    )


# ============================================================
# Progress helpers
# ============================================================

def count_finished_ilc_rows():

    df = read_excel_or_empty(
        ILC_PATH
    )


    if df.empty:

        return 0


    return len(
        df
    )


def print_progress():

    total_ilc_units = (
        len(EXPERIMENTS)
        * 4
        * len(ZERO_RATES)
    )


    print(
        f"Existing ILC rows: "
        f"{count_finished_ilc_rows()}/"
        f"{total_ilc_units}"
    )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "RQ1 NLP - PERTURBATION "
        "STRENGTH ROBUSTNESS"
    )

    print(
        "Crash-safe incremental version"
    )

    print(
        "=" * 80
    )

    print(
        f"Device     : {DEVICE}"
    )

    print(
        f"K          : {K}"
    )

    print(
        f"M          : {M}"
    )

    print(
        f"Zero rates : {ZERO_RATES}"
    )

    print(
        "Policy     : model1 final only"
    )

    print(
        f"Cache root : {CACHE_ROOT}"
    )

    print_progress()


    for exp in EXPERIMENTS:

        dataset = exp[
            "dataset"
        ]

        architecture = exp[
            "architecture"
        ]

        checkpoint = exp[
            "checkpoint"
        ]


        model_name = (
            f"{dataset}_"
            f"{architecture}"
        )


        print(
            "\n"
            + "=" * 80
        )

        print(
            f"{architecture.upper()} | "
            f"{dataset}"
        )

        print(
            f"Checkpoint: "
            f"{checkpoint}"
        )

        print(
            "=" * 80
        )


        checkpoint_path = Path(
            checkpoint
        )


        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: "
                f"{checkpoint}"
            )


        # ----------------------------------------------------
        # If every ILC row and every summary row for this model
        # are complete, skip loading the model entirely.
        # ----------------------------------------------------

        all_model_units_done = True


        for layer_key in [
            "early",
            "middle",
            "late",
            "classifier",
        ]:

            layer_info = (
                LAYERS[
                    architecture
                ][
                    layer_key
                ]
            )


            layer_name = (
                layer_info[
                    "parameter"
                ]
            )


            for zero_rate in ZERO_RATES:

                if not ilc_already_finished(
                    dataset=dataset,
                    model_name=model_name,
                    architecture=architecture,
                    layer_key=layer_key,
                    layer_name=layer_name,
                    zero_rate=zero_rate,
                ):

                    all_model_units_done = False
                    break


            if not summary_already_finished(
                dataset=dataset,
                model_name=model_name,
                architecture=architecture,
                layer_key=layer_key,
                layer_name=layer_name,
            ):

                all_model_units_done = False


            if not all_model_units_done:
                break


        if all_model_units_done:

            print(
                "All strength results already finished. "
                "Skip entire model."
            )

            continue


        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model = (
            load_model_from_path(
                dataset_name=dataset,
                architecture=architecture,
                checkpoint_path=checkpoint,
                device=DEVICE,
            )
        )


        verify_layer_names(
            model,
            architecture,
        )


        # ----------------------------------------------------
        # Dataset
        # ----------------------------------------------------

        loader = build_loader(
            exp
        )


        # ----------------------------------------------------
        # Original predictions
        # ----------------------------------------------------

        original_probs = (
            get_original_probs(
                model=model,
                loader=loader,
                dataset=dataset,
                architecture=architecture,
            )
        )


        print(
            "Original probability shape:",
            original_probs.shape,
        )


        # ----------------------------------------------------
        # Four configured layers
        # ----------------------------------------------------

        for layer_key in [
            "early",
            "middle",
            "late",
            "classifier",
        ]:

            layer_info = (
                LAYERS[
                    architecture
                ][
                    layer_key
                ]
            )


            layer_name = (
                layer_info[
                    "parameter"
                ]
            )


            layer_position = (
                layer_info[
                    "position"
                ]
            )


            print(
                "\n"
                + "-" * 80
            )

            print(
                f"{layer_key}: "
                f"{layer_position}"
            )

            print(
                layer_name
            )


            # ------------------------------------------------
            # We retain the first Monte Carlo PRF for each
            # strength, matching the previous implementation.
            # Cached run_01 makes this crash-safe.
            # ------------------------------------------------

            strength_prfs_cflc = {}


            for zero_rate in ZERO_RATES:

                print(
                    f"\nZero rate = "
                    f"{zero_rate}"
                )


                run_prfs = []


                # --------------------------------------------
                # Every run is independently cached.
                # --------------------------------------------

                for m in range(
                    M
                ):

                    prf = (
                        get_or_compute_prf_run(
                            model=model,
                            loader=loader,
                            dataset=dataset,
                            architecture=architecture,
                            layer_key=layer_key,
                            layer_name=layer_name,
                            original_probs=original_probs,
                            zero_rate=zero_rate,
                            run_index=m,
                        )
                    )


                    run_prfs.append(
                        prf
                    )


                # First run is used for cross-strength CFLC
                strength_prfs_cflc[
                    zero_rate
                ] = run_prfs[0]


                # --------------------------------------------
                # ILC result:
                # only compute/write if Excel does not already
                # contain this exact experiment unit.
                # --------------------------------------------

                if ilc_already_finished(
                    dataset=dataset,
                    model_name=model_name,
                    architecture=architecture,
                    layer_key=layer_key,
                    layer_name=layer_name,
                    zero_rate=zero_rate,
                ):

                    print(
                        "ILC already saved. "
                        "Skip Excel write."
                    )


                else:

                    all_prfs = np.stack(
                        run_prfs,
                        axis=0,
                    )


                    ilc = compute_ilc(
                        all_prfs
                    )


                    record = {

                        "dataset":
                            dataset,

                        "model":
                            model_name,

                        "architecture":
                            architecture,

                        "model_id":
                            "model1",

                        "checkpoint":
                            "final",

                        "layer_key":
                            layer_key,

                        "layer":
                            layer_name,

                        "layer_position":
                            layer_position,

                        "zero_rate":
                            zero_rate,

                        "ILC":
                            ilc[
                                "mean"
                            ],

                        "ILC_std":
                            ilc[
                                "std"
                            ],

                        "n_comparisons":
                            ilc[
                                "n"
                            ],

                        "K":
                            K,

                        "M":
                            M,
                    }


                    append_or_replace_row(
                        path=ILC_PATH,
                        record=record,
                        identity_columns=[
                            "dataset",
                            "model",
                            "architecture",
                            "layer_key",
                            "layer",
                            "zero_rate",
                            "K",
                            "M",
                        ],
                    )


                    print(
                        "Saved ILC:",
                        record,
                    )


                    del all_prfs


                # We only need run 1 after ILC is complete.
                # Drop references to the other M-1 arrays.
                first_run = run_prfs[0]

                del run_prfs

                strength_prfs_cflc[
                    zero_rate
                ] = first_run


                gc.collect()


                if torch.cuda.is_available():

                    torch.cuda.empty_cache()


            # =================================================
            # Cross-strength CFLC
            # =================================================

            print(
                "\nComputing cross-strength "
                "similarity..."
            )


            matrix = (
                build_cross_strength_matrix(
                    zero_rates=ZERO_RATES,
                    strength_prfs=strength_prfs_cflc,
                )
            )


            pairwise_cflc = (
                compute_pairwise_cflc_from_matrix(
                    matrix
                )
            )


            summary = {

                "dataset":
                    dataset,

                "model":
                    model_name,

                "architecture":
                    architecture,

                "model_id":
                    "model1",

                "checkpoint":
                    "final",

                "layer_key":
                    layer_key,

                "layer":
                    layer_name,

                "layer_position":
                    layer_position,

                "mean_CFLC":
                    float(
                        np.mean(
                            pairwise_cflc
                        )
                    ),

                "min_CFLC":
                    float(
                        np.min(
                            pairwise_cflc
                        )
                    ),

                "max_CFLC":
                    float(
                        np.max(
                            pairwise_cflc
                        )
                    ),

                "K":
                    K,

                "M":
                    M,
            }


            # -------------------------------------------------
            # Summary row:
            # replace same identity if it exists, no duplicates.
            # -------------------------------------------------

            append_or_replace_row(
                path=SUMMARY_PATH,
                record=summary,
                identity_columns=[
                    "dataset",
                    "model",
                    "architecture",
                    "layer_key",
                    "layer",
                    "K",
                    "M",
                ],
            )


            # -------------------------------------------------
            # CFLC matrix:
            # replace same sheet if it exists.
            # -------------------------------------------------

            save_cross_strength_matrix(
                model_name=model_name,
                layer_key=layer_key,
                zero_rates=ZERO_RATES,
                matrix=matrix,
            )


            print(
                "Saved cross-strength summary."
            )


            print(
                "Cross-strength mean:",
                summary[
                    "mean_CFLC"
                ],
            )


            print(
                "Cross-strength minimum:",
                summary[
                    "min_CFLC"
                ],
            )


            del matrix
            del pairwise_cflc
            del strength_prfs_cflc


            gc.collect()


            if torch.cuda.is_available():

                torch.cuda.empty_cache()


        # ----------------------------------------------------
        # Release model resources
        # ----------------------------------------------------

        del original_probs
        del loader
        del model


        gc.collect()


        if torch.cuda.is_available():

            torch.cuda.empty_cache()


    print(
        "\n"
        + "=" * 80
    )

    print(
        "RQ1 NLP strength analysis finished."
    )

    print(
        f"ILC results    : "
        f"{ILC_PATH}"
    )

    print(
        f"Summary        : "
        f"{SUMMARY_PATH}"
    )

    print(
        f"CFLC matrices  : "
        f"{CFLC_DIR}"
    )

    print(
        f"Run cache      : "
        f"{CACHE_ROOT}"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":

    main()
