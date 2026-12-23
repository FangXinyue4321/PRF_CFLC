#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ1 NLP - PRF Convergence Analysis
Crash-safe incremental version.

Purpose
-------
Evaluate how PRF directions converge as the number of perturbations grows.

Exactly four NLP models are used:

    AG News:
        LSTM   model1/final.pth
        GRU    model1/final.pth

    MNLI:
        BERT   model1/final_model/
        ALBERT model1/final_model/

Crash-safe behavior
-------------------
1. Original unperturbed predictions are cached once per model.
2. Each Monte Carlo convergence run is cached immediately as a compact
   per-point cosine summary:
       model × layer × run
3. Restarting the script:
       - skips completed model-layer convergence results already in Excel;
       - reuses cached completed runs for an unfinished layer;
       - computes only missing runs.
4. Once all M runs for one model-layer are available, all convergence
   points for that layer are immediately written to the model Excel.
5. Random baseline is generated once per model, cached, and written
   independently.
6. Changing layer_config.py changes the tested layers; cache identity
   includes the exact parameter name to avoid mixing incompatible layers.

Important
---------
- model1 only
- final checkpoint only
- no snapshot scanning
- no model2/model3
- exactly four configured layers per architecture
- layers are always read from configs/layer_config.py
"""
from project_paths import legacy_path, input_root, runtime_root

import gc
import os
import re
from pathlib import Path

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


PERTURBATION_POINTS = [
    1,
    2,
    5,
    10,
    15,
    20,
    25,
]


MAX_PERTURBATIONS = max(
    PERTURBATION_POINTS
)


# ============================================================
# Save paths
# ============================================================

SAVE_DIR = Path(
    os.path.join(os.environ["PRF_RQ1_OUTPUT_ROOT"], 'nlp_convergence')
)

SAVE_DIR.mkdir(
    parents=True,
    exist_ok=True,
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


def experiment_signature():
    """
    Separate caches when convergence protocol changes.
    """

    points_tag = "-".join(
        str(x)
        for x in PERTURBATION_POINTS
    )


    return (
        f"M{int(M)}_"
        f"zero{float(ZERO_RATE):.6f}_"
        f"points{points_tag}"
    )


def get_save_path(
    dataset,
    architecture,
):

    return (
        SAVE_DIR
        / (
            f"rq1_{dataset}_"
            f"{architecture}_"
            f"convergence.xlsx"
        )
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
# Excel helpers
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


def write_records_replace_identity(
    path,
    records,
    identity_mask_builder,
):
    """
    Replace an existing result block, then append new records.
    """

    old_df = read_excel_or_empty(
        path
    )


    new_df = pd.DataFrame(
        records
    )


    if old_df.empty:

        atomic_write_excel(
            path,
            new_df,
        )

        return


    mask = identity_mask_builder(
        old_df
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
# Completion checks
# ============================================================

def layer_results_finished(
    save_path,
    dataset,
    architecture,
    layer_key,
    layer,
):

    df = read_excel_or_empty(
        save_path
    )


    if df.empty:

        return False


    required = {
        "dataset",
        "model",
        "model_id",
        "checkpoint",
        "layer_key",
        "layer",
        "type",
        "perturbation_number",
        "M",
        "zero_rate",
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
        (df["model"].astype(str) == str(architecture))
        &
        (df["model_id"].astype(str) == "model1")
        &
        (df["checkpoint"].astype(str) == "final")
        &
        (df["layer_key"].astype(str) == str(layer_key))
        &
        (df["layer"].astype(str) == str(layer))
        &
        (df["type"].astype(str) == "PRF")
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


    existing_points = set(
        pd.to_numeric(
            df.loc[
                mask,
                "perturbation_number"
            ],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .tolist()
    )


    return (
        existing_points
        == set(
            PERTURBATION_POINTS
        )
    )


def random_results_finished(
    save_path,
    dataset,
    architecture,
):

    df = read_excel_or_empty(
        save_path
    )


    if df.empty:

        return False


    required = {
        "dataset",
        "model",
        "model_id",
        "checkpoint",
        "layer_key",
        "layer",
        "type",
        "perturbation_number",
        "M",
        "zero_rate",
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
        (df["model"].astype(str) == str(architecture))
        &
        (df["model_id"].astype(str) == "model1")
        &
        (df["checkpoint"].astype(str) == "final")
        &
        (df["layer_key"].astype(str) == "random")
        &
        (df["layer"].astype(str) == "random_baseline")
        &
        (df["type"].astype(str) == "Random")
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


    existing_points = set(
        pd.to_numeric(
            df.loc[
                mask,
                "perturbation_number"
            ],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .tolist()
    )


    return (
        existing_points
        == set(
            PERTURBATION_POINTS
        )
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
# Random baseline
# ============================================================

def compute_random_curve(
    num_samples,
    dim,
    points,
):

    """
    Random unit-vector baseline.

    For each sample, generate max(points) random unit vectors.
    Compare the partial average direction using n vectors with
    the final average direction using all vectors.
    """

    max_points = max(
        points
    )


    vectors = np.random.randn(
        num_samples,
        max_points,
        dim,
    ).astype(
        np.float32
    )


    norms = np.linalg.norm(
        vectors,
        axis=2,
        keepdims=True,
    )


    vectors = (
        vectors
        / (
            norms
            + 1e-12
        )
    )


    final = np.mean(
        vectors,
        axis=1,
    )


    final = (
        final
        / (
            np.linalg.norm(
                final,
                axis=1,
                keepdims=True,
            )
            + 1e-12
        )
    )


    results = []


    for n in points:

        partial = np.mean(
            vectors[
                :,
                :n,
                :
            ],
            axis=1,
        )


        partial = (
            partial
            / (
                np.linalg.norm(
                    partial,
                    axis=1,
                    keepdims=True,
                )
                + 1e-12
            )
        )


        cos = cosine_similarity_batch(
            partial,
            final,
        )


        results.append(
            {
                "layer_key":
                    "random",

                "layer":
                    "random_baseline",

                "Layer position":
                    "Random baseline",

                "type":
                    "Random",

                "perturbation_number":
                    n,

                "mean_cosine":
                    float(
                        np.mean(cos)
                    ),

                "std":
                    float(
                        np.std(cos)
                    ),
            }
        )


    return results


def get_or_compute_random_results(
    dataset,
    architecture,
    num_samples,
    dim,
):

    cache_dir = model_cache_dir(
        dataset,
        architecture,
    )


    cache_path = (
        cache_dir
        / "random_baseline.csv"
    )


    if cache_path.exists():

        print(
            "Loading cached random baseline:",
            cache_path,
        )


        return (
            pd.read_csv(
                cache_path
            )
            .to_dict(
                orient="records"
            )
        )


    results = compute_random_curve(
        num_samples=num_samples,
        dim=dim,
        points=PERTURBATION_POINTS,
    )


    temp_path = (
        cache_dir
        / "random_baseline.tmp.csv"
    )


    pd.DataFrame(
        results
    ).to_csv(
        temp_path,
        index=False,
    )


    temp_path.replace(
        cache_path
    )


    print(
        "Cached random baseline:",
        cache_path,
    )


    return results


# ============================================================
# One convergence run
# ============================================================

def compute_single_convergence_run(
    model,
    layer,
    loader,
    original_probs,
):

    """
    Run max(PERTURBATION_POINTS) perturbations once.

    Returns
    -------
    dict[int, np.ndarray]

        Each array has shape (N,) and contains the cosine
        similarity between the partial PRF direction at point n
        and the final PRF direction at max_points for each sample.
    """

    responses = []


    for k in range(
        MAX_PERTURBATIONS
    ):

        print(
            f"  Perturbation "
            f"{k + 1}/{MAX_PERTURBATIONS}",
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


        responses.append(
            (
                probs
                - original_probs
            ).astype(
                np.float32
            )
        )


    print()


    responses = np.stack(
        responses,
        axis=0,
    )
    # (K, N, C)


    final = np.mean(
        responses,
        axis=0,
    )


    final = (
        final
        / (
            np.linalg.norm(
                final,
                axis=1,
                keepdims=True,
            )
            + 1e-12
        )
    )


    result = {}


    for n in PERTURBATION_POINTS:

        partial = np.mean(
            responses[
                :n
            ],
            axis=0,
        )


        partial = (
            partial
            / (
                np.linalg.norm(
                    partial,
                    axis=1,
                    keepdims=True,
                )
                + 1e-12
            )
        )


        cos = cosine_similarity_batch(
            partial,
            final,
        ).astype(
            np.float32
        )


        result[
            int(n)
        ] = cos


    del responses
    del final

    gc.collect()


    return result


# ============================================================
# Per-run convergence cache
# ============================================================

def get_or_compute_convergence_run(
    model,
    loader,
    dataset,
    architecture,
    layer_key,
    layer,
    original_probs,
    run_index,
):

    cache_dir = layer_cache_dir(
        dataset=dataset,
        architecture=architecture,
        layer_key=layer_key,
        layer=layer,
    )


    run_path = (
        cache_dir
        / f"run_{run_index + 1:02d}.npz"
    )


    if run_path.exists():

        print(
            f"Run {run_index + 1}/{M}: "
            "load cached convergence run"
        )


        loaded = np.load(
            run_path
        )


        result = {}


        for n in PERTURBATION_POINTS:

            key = (
                f"point_{int(n)}"
            )


            if key not in loaded:

                raise ValueError(
                    "\nIncomplete convergence cache.\n"
                    f"Cache file: {run_path}\n"
                    f"Missing key: {key}\n"
                    "Delete this run cache and rerun."
                )


            values = loaded[
                key
            ]


            if (
                values.ndim != 1
                or values.shape[0]
                != original_probs.shape[0]
            ):

                raise ValueError(
                    "\nConvergence cache shape mismatch.\n"
                    f"Cache file: {run_path}\n"
                    f"Key: {key}\n"
                    f"Cached shape: {values.shape}\n"
                    f"Expected: ({original_probs.shape[0]},)\n"
                    "Delete this run cache and rerun."
                )


            result[
                int(n)
            ] = values.astype(
                np.float32
            )


        loaded.close()


        return result


    print(
        f"Run {run_index + 1}/{M}"
    )


    result = (
        compute_single_convergence_run(
            model=model,
            layer=layer,
            loader=loader,
            original_probs=original_probs,
        )
    )


    temp_path = (
        cache_dir
        / f"run_{run_index + 1:02d}.tmp.npz"
    )


    final_path = run_path


    np.savez_compressed(
        temp_path,
        **{
            f"point_{int(n)}":
                result[
                    int(n)
                ]
            for n in PERTURBATION_POINTS
        },
    )


    temp_path.replace(
        final_path
    )


    print(
        "Cached convergence run:",
        final_path,
    )


    return result


# ============================================================
# Build one layer's convergence result from cached/computed runs
# ============================================================

def compute_prf_curve_incremental(
    model,
    dataset,
    architecture,
    layer_key,
    layer,
    layer_position,
    loader,
    original_probs,
):

    print(
        "\nProcessing layer:",
        layer_key,
        "|",
        layer_position,
        "|",
        layer,
    )


    cosine_by_point = {
        n: []
        for n in PERTURBATION_POINTS
    }


    for m in range(
        M
    ):

        run_result = (
            get_or_compute_convergence_run(
                model=model,
                loader=loader,
                dataset=dataset,
                architecture=architecture,
                layer_key=layer_key,
                layer=layer,
                original_probs=original_probs,
                run_index=m,
            )
        )


        for n in PERTURBATION_POINTS:

            cosine_by_point[
                n
            ].append(
                run_result[
                    n
                ]
            )


        del run_result

        gc.collect()


    results = []


    for n in PERTURBATION_POINTS:

        values = np.concatenate(
            cosine_by_point[
                n
            ],
            axis=0,
        )


        results.append(
            {
                "layer_key":
                    layer_key,

                "layer":
                    layer,

                "Layer position":
                    layer_position,

                "type":
                    "PRF",

                "perturbation_number":
                    n,

                "mean_cosine":
                    float(
                        np.mean(
                            values
                        )
                    ),

                "std":
                    float(
                        np.std(
                            values
                        )
                    ),
            }
        )


        del values


    return results


# ============================================================
# Metadata
# ============================================================

def add_metadata(
    records,
    dataset,
    architecture,
):

    for record in records:

        record[
            "dataset"
        ] = dataset

        record[
            "model"
        ] = architecture

        record[
            "model_id"
        ] = "model1"

        record[
            "checkpoint"
        ] = "final"

        record[
            "M"
        ] = M

        record[
            "zero_rate"
        ] = ZERO_RATE


    return records


# ============================================================
# Save one layer immediately
# ============================================================

def save_layer_results(
    save_path,
    records,
    dataset,
    architecture,
    layer_key,
    layer,
):

    records = add_metadata(
        records=records,
        dataset=dataset,
        architecture=architecture,
    )


    def identity_mask(
        df,
    ):

        required = {
            "dataset",
            "model",
            "model_id",
            "checkpoint",
            "layer_key",
            "layer",
            "type",
            "M",
            "zero_rate",
        }


        if not required.issubset(
            set(
                df.columns
            )
        ):

            return pd.Series(
                False,
                index=df.index,
                dtype=bool,
            )


        return (
            (df["dataset"].astype(str) == str(dataset))
            &
            (df["model"].astype(str) == str(architecture))
            &
            (df["model_id"].astype(str) == "model1")
            &
            (df["checkpoint"].astype(str) == "final")
            &
            (df["layer_key"].astype(str) == str(layer_key))
            &
            (df["layer"].astype(str) == str(layer))
            &
            (df["type"].astype(str) == "PRF")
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


    write_records_replace_identity(
        path=save_path,
        records=records,
        identity_mask_builder=identity_mask,
    )


# ============================================================
# Save random baseline immediately
# ============================================================

def save_random_results(
    save_path,
    records,
    dataset,
    architecture,
):

    records = add_metadata(
        records=records,
        dataset=dataset,
        architecture=architecture,
    )


    def identity_mask(
        df,
    ):

        required = {
            "dataset",
            "model",
            "model_id",
            "checkpoint",
            "layer_key",
            "layer",
            "type",
            "M",
            "zero_rate",
        }


        if not required.issubset(
            set(
                df.columns
            )
        ):

            return pd.Series(
                False,
                index=df.index,
                dtype=bool,
            )


        return (
            (df["dataset"].astype(str) == str(dataset))
            &
            (df["model"].astype(str) == str(architecture))
            &
            (df["model_id"].astype(str) == "model1")
            &
            (df["checkpoint"].astype(str) == "final")
            &
            (df["layer_key"].astype(str) == "random")
            &
            (df["layer"].astype(str) == "random_baseline")
            &
            (df["type"].astype(str) == "Random")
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


    write_records_replace_identity(
        path=save_path,
        records=records,
        identity_mask_builder=identity_mask,
    )


# ============================================================
# Progress
# ============================================================

def print_model_progress(
    save_path,
    dataset,
    architecture,
):

    df = read_excel_or_empty(
        save_path
    )


    if df.empty:

        print(
            "Existing rows for this model: 0/35"
        )

        return


    mask = (
        (df.get(
            "dataset",
            pd.Series(
                "",
                index=df.index,
            )
        ).astype(str) == str(dataset))
        &
        (df.get(
            "model",
            pd.Series(
                "",
                index=df.index,
            )
        ).astype(str) == str(architecture))
    )


    print(
        "Existing rows for this model:",
        f"{int(mask.sum())}/35"
    )


# ============================================================
# Main
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "RQ1 NLP - PRF CONVERGENCE"
    )

    print(
        "Crash-safe incremental version"
    )

    print(
        "=" * 80
    )

    print(
        f"Device              : {DEVICE}"
    )

    print(
        f"M                   : {M}"
    )

    print(
        f"Zero rate           : {ZERO_RATE}"
    )

    print(
        f"Perturbation points : "
        f"{PERTURBATION_POINTS}"
    )

    print(
        f"Max perturbations   : "
        f"{MAX_PERTURBATIONS}"
    )

    print(
        "Policy              : "
        "model1 final only"
    )

    print(
        f"Cache root          : "
        f"{CACHE_ROOT}"
    )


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


        save_path = get_save_path(
            dataset,
            architecture,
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
            f"Result file: "
            f"{save_path}"
        )

        print_model_progress(
            save_path,
            dataset,
            architecture,
        )

        print(
            "=" * 80
        )


        # ----------------------------------------------------
        # Determine completion before loading the model.
        # ----------------------------------------------------

        all_layers_done = True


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


            if not layer_results_finished(
                save_path=save_path,
                dataset=dataset,
                architecture=architecture,
                layer_key=layer_key,
                layer=layer_info[
                    "parameter"
                ],
            ):

                all_layers_done = False
                break


        random_done = (
            random_results_finished(
                save_path=save_path,
                dataset=dataset,
                architecture=architecture,
            )
        )


        if (
            all_layers_done
            and random_done
        ):

            print(
                "All convergence results already "
                "finished. Skip entire model."
            )

            continue


        checkpoint_path = Path(
            checkpoint
        )


        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: "
                f"{checkpoint}"
            )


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
        # Original prediction:
        # cached once per model.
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


        num_samples = (
            original_probs.shape[0]
        )


        num_classes = (
            original_probs.shape[1]
        )


        # ----------------------------------------------------
        # Random baseline:
        # independent save unit.
        # ----------------------------------------------------

        if random_done:

            print(
                "\nRandom baseline already saved. "
                "Skip."
            )


        else:

            print(
                "\nComputing / loading random "
                "baseline..."
            )


            random_results = (
                get_or_compute_random_results(
                    dataset=dataset,
                    architecture=architecture,
                    num_samples=num_samples,
                    dim=num_classes,
                )
            )


            save_random_results(
                save_path=save_path,
                records=random_results,
                dataset=dataset,
                architecture=architecture,
            )


            print(
                "Saved random baseline."
            )


            del random_results

            gc.collect()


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


            layer = layer_info[
                "parameter"
            ]


            layer_position = (
                layer_info[
                    "position"
                ]
            )


            if layer_results_finished(
                save_path=save_path,
                dataset=dataset,
                architecture=architecture,
                layer_key=layer_key,
                layer=layer,
            ):

                print(
                    "\nSkip finished model-layer:",
                    layer_key,
                    "|",
                    layer,
                )

                continue


            # ------------------------------------------------
            # Each M run is cached immediately.
            # Once all M exist, this returns all 7 points.
            # ------------------------------------------------

            layer_results = (
                compute_prf_curve_incremental(
                    model=model,
                    dataset=dataset,
                    architecture=architecture,
                    layer_key=layer_key,
                    layer=layer,
                    layer_position=layer_position,
                    loader=loader,
                    original_probs=original_probs,
                )
            )


            # ------------------------------------------------
            # Immediate Excel save:
            # one completed model-layer = seven saved rows.
            # ------------------------------------------------

            save_layer_results(
                save_path=save_path,
                records=layer_results,
                dataset=dataset,
                architecture=architecture,
                layer_key=layer_key,
                layer=layer,
            )


            print(
                "Saved completed model-layer:",
                layer_key,
                "|",
                layer,
            )


            del layer_results

            gc.collect()


            if torch.cuda.is_available():

                torch.cuda.empty_cache()


        # ----------------------------------------------------
        # Release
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
        "RQ1 NLP convergence finished."
    )

    print(
        f"Results directory: "
        f"{SAVE_DIR}"
    )

    print(
        f"Cache directory  : "
        f"{CACHE_ROOT}"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":

    main()
