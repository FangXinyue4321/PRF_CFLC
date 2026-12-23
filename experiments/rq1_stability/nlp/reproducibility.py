#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ1 NLP - ILC only
Crash-safe incremental version.

Purpose
-------
Evaluate PRF reproducibility for exactly four NLP architectures:

    AG News:
        LSTM  model1/final.pth
        GRU   model1/final.pth

    MNLI:
        BERT   model1/final_model/
        ALBERT model1/final_model/

Crash-safe behavior
-------------------
1. Final Excel result is saved immediately after one model-layer is complete.
2. Every independent PRF Monte Carlo run is cached immediately as .npy.
3. Restarting the script automatically:
       - skips model-layers already present in the Excel result;
       - reuses cached PRF runs for an unfinished layer;
       - computes only missing runs.
4. Original unperturbed predictions are cached once per model and reused.
5. Cache identity includes K, M and zero_rate to avoid accidentally mixing
   incompatible experiment settings.

Important
---------
- model1 only
- final checkpoint only
- no snapshots
- no model2/model3
- no ILS
- no significance test against ILS
- no configs.rq1_config dependency
- layers are always read from configs/layer_config.py
"""
from project_paths import legacy_path, input_root, runtime_root

import gc
import os
import json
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
    ZERO_RATE,
    K,
    M,
)

from configs.layer_config import LAYERS


# ============================================================
# Device
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Save paths
# ============================================================

SAVE_DIR = Path(
    os.path.join(os.environ["PRF_RQ1_OUTPUT_ROOT"], 'nlp_table1')
)

SAVE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


SAVE_PATH = (
    SAVE_DIR
    / "rq1_nlp_ilc.xlsx"
)


CACHE_ROOT = (
    SAVE_DIR
    / "cache"
)

CACHE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Exactly four RQ1 NLP models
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


# ============================================================
# Utility helpers
# ============================================================

def safe_name(
    text,
):
    """
    Convert a parameter name into a filesystem-safe component.
    """

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(text),
    )


def experiment_signature():
    """
    Signature for cache separation.

    If K / M / zero_rate changes, a different cache directory is used.
    """

    return (
        f"K{K}_"
        f"M{M}_"
        f"zero{float(ZERO_RATE):.6f}"
    )


def model_cache_dir(
    dataset,
    architecture,
):
    path = (
        CACHE_ROOT
        / experiment_signature()
        / f"{dataset}_{architecture}_model1_final"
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
    layer,
):
    path = (
        model_cache_dir(
            dataset,
            architecture,
        )
        / (
            f"{layer_key}__"
            f"{safe_name(layer)}"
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
# Original prediction cache
# ============================================================

def get_original_probs(
    model,
    loader,
    dataset,
    architecture,
):
    """
    Compute original predictions once per model and cache them.

    Cache is keyed by current K/M/zero_rate signature for simplicity.
    """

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
        "\nComputing original predictions once..."
    )

    original_probs = inference(
        model,
        loader,
        DEVICE,
    ).astype(
        np.float32
    )


    # Atomic-ish save:
    # write temporary file, then replace target.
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
# One Monte Carlo PRF run
# ============================================================

def compute_single_prf_run(
    model,
    layer,
    loader,
    original_probs,
    run_index,
):

    print(
        f"Run {run_index + 1}/{M}"
    )


    response_sum = np.zeros_like(
        original_probs,
        dtype=np.float32,
    )


    for k in range(K):

        print(
            f"  Perturbation {k + 1}/{K}",
            end="\r",
        )


        backup = (
            apply_weight_ablation(
                model,
                layer,
                ZERO_RATE,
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
                layer,
                backup,
            )


        response_sum += (
            probs
            - original_probs
        )


    print()


    direction = (
        response_sum
        / K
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
# PRF directions with per-run cache
# ============================================================

def compute_prf_directions_incremental(
    model,
    dataset,
    architecture,
    layer_key,
    layer,
    loader,
    original_probs,
):

    print(
        "Processing layer:",
        layer,
    )


    cache_dir = layer_cache_dir(
        dataset=dataset,
        architecture=architecture,
        layer_key=layer_key,
        layer=layer,
    )


    all_runs = []


    for m in range(M):

        run_path = (
            cache_dir
            / f"run_{m + 1:02d}.npy"
        )


        # ----------------------------------------------------
        # Reuse completed Monte Carlo run
        # ----------------------------------------------------

        if run_path.exists():

            print(
                f"Run {m + 1}/{M}: "
                f"load cached PRF"
            )

            direction = np.load(
                run_path
            )


            # Basic shape validation
            if (
                direction.shape
                != original_probs.shape
            ):

                raise ValueError(
                    "\nCached PRF shape mismatch.\n"
                    f"Cache file: {run_path}\n"
                    f"Cached shape: "
                    f"{direction.shape}\n"
                    f"Expected shape: "
                    f"{original_probs.shape}\n"
                    "Delete this layer cache and rerun."
                )


        # ----------------------------------------------------
        # Compute missing Monte Carlo run
        # ----------------------------------------------------

        else:

            direction = (
                compute_single_prf_run(
                    model=model,
                    layer=layer,
                    loader=loader,
                    original_probs=original_probs,
                    run_index=m,
                )
            )


            temp_path = (
                cache_dir
                / f"run_{m + 1:02d}.tmp.npy"
            )


            np.save(
                temp_path,
                direction,
            )


            temp_path.replace(
                run_path
            )


            print(
                f"Cached PRF run: "
                f"{run_path}"
            )


        all_runs.append(
            direction
        )


    return np.stack(
        all_runs,
        axis=0,
    )


# ============================================================
# ILC
# ============================================================

def compute_ilc(
    all_dirs,
):

    values = []


    for a, b in combinations(
        range(
            all_dirs.shape[0]
        ),
        2,
    ):

        cos = (
            cosine_similarity_batch(
                all_dirs[a],
                all_dirs[b],
            )
        )

        values.append(
            cos
        )


    values = np.concatenate(
        values,
        axis=0,
    )


    return {
        "ILC":
            float(
                np.mean(values)
            ),

        "ILC_std":
            float(
                np.std(values)
            ),

        "n_comparisons":
            int(
                values.size
            ),
    }


# ============================================================
# Excel helpers
# ============================================================

def load_existing_results():

    if not SAVE_PATH.exists():

        return pd.DataFrame()


    try:

        return pd.read_excel(
            SAVE_PATH
        )


    except Exception as e:

        raise RuntimeError(
            f"Failed to read existing Excel: "
            f"{SAVE_PATH}"
        ) from e


def already_finished(
    dataset,
    architecture,
    layer_key,
    layer,
):
    """
    A result is considered complete only if the identifying columns match.

    This allows old completed rows to be reused while preventing accidental
    skipping if the selected parameter changes in layer_config.py.
    """

    df = load_existing_results()


    if df.empty:
        return False


    required_columns = {
        "dataset",
        "model",
        "layer_key",
        "layer",
        "K",
        "M",
        "zero_rate",
    }


    if not required_columns.issubset(
        set(
            df.columns
        )
    ):
        return False


    mask = (
        (df["dataset"].astype(str) == str(dataset))
        &
        (df["model"].astype(str) == str(architecture))
        &
        (df["layer_key"].astype(str) == str(layer_key))
        &
        (df["layer"].astype(str) == str(layer))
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
        &
        np.isclose(
            pd.to_numeric(
                df["zero_rate"],
                errors="coerce",
            ),
            float(ZERO_RATE),
            equal_nan=False,
        )
    )


    return bool(
        mask.any()
    )


def append_result(
    result,
):
    """
    Save immediately after one model-layer result is complete.

    The full Excel file is rewritten using existing + new rows.
    For only 16 rows total this is simple and robust.
    """

    new_df = pd.DataFrame(
        [result]
    )


    if SAVE_PATH.exists():

        old_df = pd.read_excel(
            SAVE_PATH
        )


        # ----------------------------------------------------
        # De-duplicate exact experiment identity
        # ----------------------------------------------------

        if not old_df.empty:

            identity_mask = (
                (old_df["dataset"].astype(str) == str(result["dataset"]))
                &
                (old_df["model"].astype(str) == str(result["model"]))
                &
                (old_df["layer_key"].astype(str) == str(result["layer_key"]))
                &
                (old_df["layer"].astype(str) == str(result["layer"]))
            )


            if "K" in old_df.columns:

                identity_mask &= (
                    pd.to_numeric(
                        old_df["K"],
                        errors="coerce",
                    )
                    == int(result["K"])
                )


            if "M" in old_df.columns:

                identity_mask &= (
                    pd.to_numeric(
                        old_df["M"],
                        errors="coerce",
                    )
                    == int(result["M"])
                )


            if "zero_rate" in old_df.columns:

                identity_mask &= np.isclose(
                    pd.to_numeric(
                        old_df["zero_rate"],
                        errors="coerce",
                    ),
                    float(
                        result[
                            "zero_rate"
                        ]
                    ),
                    equal_nan=False,
                )


            old_df = old_df.loc[
                ~identity_mask
            ].copy()


        df = pd.concat(
            [
                old_df,
                new_df,
            ],
            ignore_index=True,
        )


    else:

        df = new_df


    # Stable display order
    preferred_order = [
        "dataset",
        "model",
        "model_id",
        "checkpoint",
        "layer_key",
        "layer",
        "Layer position",
        "ILC",
        "ILC_std",
        "n_comparisons",
        "K",
        "M",
        "zero_rate",
    ]


    existing_order = [
        c
        for c in preferred_order
        if c in df.columns
    ]


    extra_columns = [
        c
        for c in df.columns
        if c not in existing_order
    ]


    df = df[
        existing_order
        + extra_columns
    ]


    # Atomic-ish Excel replacement
    temp_path = (
        SAVE_DIR
        / "rq1_nlp_ilc.tmp.xlsx"
    )


    df.to_excel(
        temp_path,
        index=False,
    )


    temp_path.replace(
        SAVE_PATH
    )


# ============================================================
# Model validation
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


    for layer_key in [
        "early",
        "middle",
        "late",
        "classifier",
    ]:

        if layer_key not in LAYERS[
            architecture
        ]:

            raise ValueError(
                f"{architecture} missing "
                f"layer key: {layer_key}"
            )


        target = (
            LAYERS[
                architecture
            ][
                layer_key
            ][
                "parameter"
            ]
        )


        if target not in parameter_names:

            raise ValueError(
                "\nLayer config mismatch.\n"
                f"Architecture: "
                f"{architecture}\n"
                f"Layer key: "
                f"{layer_key}\n"
                f"Missing parameter: "
                f"{target}\n"
            )


# ============================================================
# Progress summary
# ============================================================

def print_existing_progress():

    if not SAVE_PATH.exists():

        print(
            "Existing completed rows: 0/16"
        )

        return


    df = pd.read_excel(
        SAVE_PATH
    )


    print(
        f"Existing completed rows: "
        f"{len(df)}/16"
    )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "RQ1 NLP - ILC ONLY"
    )

    print(
        "Crash-safe incremental version"
    )

    print(
        "=" * 80
    )

    print(
        f"Device    : {DEVICE}"
    )

    print(
        f"K         : {K}"
    )

    print(
        f"M         : {M}"
    )

    print(
        f"Zero rate : {ZERO_RATE}"
    )

    print(
        f"Save path : {SAVE_PATH}"
    )

    print(
        f"Cache root: {CACHE_ROOT}"
    )

    print(
        "Models    : LSTM, GRU, BERT, ALBERT"
    )

    print(
        "Policy    : model1 final only"
    )

    print_existing_progress()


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


        # ----------------------------------------------------
        # Check if every configured layer for this model
        # is already complete BEFORE loading model/dataset.
        # ----------------------------------------------------

        model_layers_finished = True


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


            if not already_finished(
                dataset=dataset,
                architecture=architecture,
                layer_key=layer_key,
                layer=layer_info[
                    "parameter"
                ],
            ):

                model_layers_finished = False
                break


        if model_layers_finished:

            print(
                "\n"
                + "=" * 80
            )

            print(
                f"{architecture.upper()} | "
                f"{dataset}"
            )

            print(
                "All four layers already finished. "
                "Skip entire model."
            )

            print(
                "=" * 80
            )

            continue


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


        if not Path(
            checkpoint
        ).exists():

            raise FileNotFoundError(
                f"Checkpoint not found: "
                f"{checkpoint}"
            )


        # ----------------------------------------------------
        # Load model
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
        # Load dataset
        # ----------------------------------------------------

        loader = build_loader(
            exp
        )


        # ----------------------------------------------------
        # Original prediction:
        # cached once per model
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
        # Four fixed logical positions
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


            layer = layer_info[
                "parameter"
            ]


            layer_position = (
                layer_info[
                    "position"
                ]
            )


            print(
                "\nLayer:",
                layer_key,
                "|",
                layer_position,
                "|",
                layer,
            )


            # =================================================
            # Final Excel result already exists:
            # skip the whole model-layer.
            # =================================================

            if already_finished(
                dataset=dataset,
                architecture=architecture,
                layer_key=layer_key,
                layer=layer,
            ):

                print(
                    "Skip finished model-layer:",
                    layer,
                )

                continue


            # =================================================
            # Compute / recover individual M runs.
            # Each run is saved immediately.
            # =================================================

            all_dirs = (
                compute_prf_directions_incremental(
                    model=model,
                    dataset=dataset,
                    architecture=architecture,
                    layer_key=layer_key,
                    layer=layer,
                    loader=loader,
                    original_probs=original_probs,
                )
            )


            # =================================================
            # Compute ILC once all M runs exist.
            # =================================================

            stats = compute_ilc(
                all_dirs
            )


            result = {

                "dataset":
                    dataset,

                "model":
                    architecture,

                "model_id":
                    "model1",

                "checkpoint":
                    "final",

                "layer_key":
                    layer_key,

                "layer":
                    layer,

                "Layer position":
                    layer_position,

                "ILC":
                    stats[
                        "ILC"
                    ],

                "ILC_std":
                    stats[
                        "ILC_std"
                    ],

                "n_comparisons":
                    stats[
                        "n_comparisons"
                    ],

                "K":
                    K,

                "M":
                    M,

                "zero_rate":
                    ZERO_RATE,
            }


            # =================================================
            # Immediate Excel save:
            # one completed model-layer = one saved row.
            # =================================================

            append_result(
                result
            )


            print(
                "Saved model-layer result:",
                result,
            )


            del all_dirs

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
        "RQ1 NLP ILC experiment finished."
    )

    print(
        f"Results: "
        f"{SAVE_PATH}"
    )

    print(
        f"Cache  : "
        f"{CACHE_ROOT}"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":

    main()
