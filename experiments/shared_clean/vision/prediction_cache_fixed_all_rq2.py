"""
RQ2 Function Prediction Cache Generation

Final architecture-aware version.

Responsibilities
----------------
- Scan all registered datasets under saved_models.
- Scan all architecture folders.
- ONLY enter aug1 and aug2.
- Recursively find every .pth checkpoint below aug1 / aug2.
- Build one deterministic evaluation DataLoader per
  (dataset, architecture) group.
- Use architecture-aware preprocessing through datasets.load_dataset().
- Run each checkpoint once.
- Cache:
    probabilities
    predicted labels
    ground-truth labels
    accuracy
- Mirror the saved_models directory structure under saved_predictions.
- Skip prediction caches that already exist.

Performance changes
-------------------
- Cache batch size is explicitly 256 where supported by the unified loader.
- Jobs are grouped by (dataset, architecture), not dataset alone.
- Labels are collected during the same inference pass as probabilities,
  avoiding the old extra full pass over the evaluation dataset.
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path

import gc
import numpy as np
import torch

from models.loader import load_model_from_path

from datasets import (
    DATASET_REGISTRY,
    DEFAULT_SPLIT,
    load_dataset,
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


# ==========================================================
# 2. RQ2 folders to process
# ==========================================================

RQ2_AUGMENTATIONS = (
    "aug1",
    "aug2",
)


# ==========================================================
# 3. Cache loader configuration
# ==========================================================

CACHE_BATCH_SIZE = 256

NUM_WORKERS = 4

PIN_MEMORY = True

CACHE_VERSION = "2026-09-29-architecture-aware-v2"


# ==========================================================
# 4. Device
# ==========================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ==========================================================
# 5. Global path checks
# ==========================================================

if not MODEL_ROOT.exists():

    raise FileNotFoundError(
        f"Model root does not exist:\n"
        f"{MODEL_ROOT}"
    )


PREDICTION_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ==========================================================
# 6. Preprocessing description
# ==========================================================

def describe_preprocessing(
    dataset_name: str,
    architecture: str,
):
    """
    Human-readable description used only for sanity-check logging.
    """

    if (
        dataset_name == "tinyimagenet"
        and architecture == "vit_tiny"
    ):
        return (
            "Resize -> ToTensor -> "
            "ImageNet Normalize"
        )

    if (
        dataset_name == "food101"
        and architecture == "vit_small"
    ):
        return (
            "Resize -> ToTensor -> "
            "ImageNet Normalize"
        )

    if dataset_name in {
        "tinyimagenet",
        "food101",
    }:
        return (
            "Resize -> ToTensor "
            "(project default/CNN path)"
        )

    return (
        "dataset loader default preprocessing"
    )


# ==========================================================
# 7. Discover ALL RQ2 checkpoints
# ==========================================================

def discover_rq2_model_jobs():
    """
    Discover every .pth file recursively under:

        MODEL_ROOT/
            <dataset>/
                <architecture>/
                    aug1/
                        **/*.pth
                    aug2/
                        **/*.pth

    Any checkpoint outside aug1 / aug2 is ignored.
    """

    jobs = []

    dataset_dirs = sorted(
        path
        for path in MODEL_ROOT.iterdir()
        if path.is_dir()
    )

    for dataset_dir in dataset_dirs:

        dataset_name = dataset_dir.name

        if dataset_name not in DATASET_REGISTRY:

            print(
                "[WARNING] Dataset folder is not registered "
                "in DATASET_REGISTRY and will be ignored: "
                f"{dataset_name}"
            )

            continue

        architecture_dirs = sorted(
            path
            for path in dataset_dir.iterdir()
            if path.is_dir()
        )

        for architecture_dir in architecture_dirs:

            architecture = architecture_dir.name

            for augmentation in RQ2_AUGMENTATIONS:

                aug_dir = (
                    architecture_dir
                    / augmentation
                )

                if not aug_dir.is_dir():
                    continue

                model_files = sorted(
                    aug_dir.rglob("*.pth")
                )

                for model_path in model_files:

                    jobs.append(
                        {
                            "dataset_name": dataset_name,
                            "architecture": architecture,
                            "augmentation": augmentation,
                            "model_path": model_path,
                        }
                    )

    return jobs


# ==========================================================
# 8. Convert model path to mirrored prediction path
# ==========================================================

def get_output_path(
    model_path: Path,
):
    """
    Mirror the complete path below MODEL_ROOT into PREDICTION_ROOT.
    """

    relative_path = (
        model_path.relative_to(
            MODEL_ROOT
        )
    )

    return (
        PREDICTION_ROOT
        / relative_path.parent
        / (
            f"{relative_path.stem}"
            f"_predictions.npz"
        )
    )


# ==========================================================
# 9. Run prediction inference
# ==========================================================

@torch.no_grad()
def predict_model(
    model,
    data_loader,
    device,
):
    """
    Run one model over the full evaluation set.

    Labels are collected during the same pass so the dataset
    is not traversed twice.

    Returns
    -------
    probs:
        numpy.ndarray, shape (N, C)

    predictions:
        numpy.ndarray, shape (N,)

    labels:
        numpy.ndarray, shape (N,)
    """

    model.eval()

    all_probs = []
    all_labels = []

    for batch in data_loader:

        if (
            not isinstance(
                batch,
                (tuple, list)
            )
            or len(batch) < 2
        ):

            raise ValueError(
                "Data loader must return "
                "(images, labels)."
            )

        images = (
            batch[0]
            .to(
                device,
                non_blocking=True,
            )
        )

        batch_labels = (
            batch[1]
            .detach()
            .cpu()
            .numpy()
        )

        logits = model(
            images
        )

        probs = torch.softmax(
            logits,
            dim=1,
        )

        all_probs.append(
            probs
            .detach()
            .cpu()
            .numpy()
        )

        all_labels.append(
            batch_labels
        )

    probs = np.concatenate(
        all_probs,
        axis=0,
    )

    labels = np.concatenate(
        all_labels,
        axis=0,
    )

    predictions = np.argmax(
        probs,
        axis=1,
    )

    return (
        probs,
        predictions,
        labels,
    )


# ==========================================================
# 10. Compute accuracy
# ==========================================================

def compute_accuracy(
    predictions,
    labels,
):
    """
    Compute classification accuracy in [0, 1].
    """

    if predictions.shape != labels.shape:

        raise ValueError(
            "Prediction / label shape mismatch: "
            f"{predictions.shape} vs "
            f"{labels.shape}"
        )

    return float(
        np.mean(
            predictions == labels
        )
    )


# ==========================================================
# 11. Save prediction cache
# ==========================================================

def save_prediction_cache(
    output_path: Path,
    probs: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    accuracy: float,
    model_path: Path,
    dataset_name: str,
    architecture: str,
    augmentation: str,
):
    """
    Save prediction arrays and metadata.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,

        probs=probs,
        predictions=predictions,
        labels=labels,

        accuracy=np.float32(
            accuracy
        ),

        dataset=dataset_name,
        architecture=architecture,
        augmentation=augmentation,

        preprocessing=describe_preprocessing(
            dataset_name,
            architecture,
        ),

        batch_size=np.int32(
            CACHE_BATCH_SIZE
        ),

        model_path=str(
            model_path
        ),

        cache_version=CACHE_VERSION,
    )


# ==========================================================
# 12. Process one model
# ==========================================================

def process_one_model(
    model_path: Path,
    dataset_name: str,
    architecture: str,
    augmentation: str,
    data_loader,
):
    """
    Generate prediction cache for one RQ2 checkpoint.

    Existing caches are skipped before loading the model.
    """

    output_path = get_output_path(
        model_path=model_path,
    )

    relative_model_path = (
        model_path.relative_to(
            MODEL_ROOT
        )
    )

    relative_output_path = (
        output_path.relative_to(
            PREDICTION_ROOT
        )
    )

    if output_path.exists():

        print(
            f"[SKIP] "
            f"{relative_model_path}"
        )

        return "skipped"

    print()
    print("=" * 70)

    print(
        f"Processing   : "
        f"{relative_model_path}"
    )

    print(
        f"Output       : "
        f"{relative_output_path}"
    )

    print(
        f"Dataset      : "
        f"{dataset_name}"
    )

    print(
        f"Architecture : "
        f"{architecture}"
    )

    print(
        f"Augmentation : "
        f"{augmentation}"
    )

    print("=" * 70)

    model = None

    try:

        # --------------------------------------------------
        # 1. Load checkpoint
        # --------------------------------------------------

        print(
            "[1/3] Loading model..."
        )

        model = load_model_from_path(
            dataset_name=dataset_name,
            architecture=architecture,
            checkpoint_path=str(
                model_path
            ),
            device=DEVICE,
        )

        # --------------------------------------------------
        # 2. Forward inference
        # --------------------------------------------------

        print(
            "[2/3] Running prediction inference..."
        )

        (
            probs,
            predictions,
            labels,
        ) = predict_model(
            model=model,
            data_loader=data_loader,
            device=DEVICE,
        )

        # --------------------------------------------------
        # Sanity checks
        # --------------------------------------------------

        if not np.isfinite(probs).all():
            raise ValueError(
                "Probability matrix contains NaN or Inf."
            )

        row_sums = probs.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-4, rtol=1e-4):
            raise ValueError(
                "Probability rows do not sum to 1 within tolerance."
            )

        if probs.ndim != 2:

            raise ValueError(
                "Expected probability matrix with "
                f"2 dimensions, got: {probs.shape}"
            )

        if (
            probs.shape[0]
            != labels.shape[0]
        ):

            raise ValueError(
                "Prediction / label sample-count mismatch: "
                f"{probs.shape[0]} vs "
                f"{labels.shape[0]}"
            )

        if (
            predictions.shape[0]
            != labels.shape[0]
        ):

            raise ValueError(
                "Hard prediction / label "
                "sample-count mismatch."
            )

        # --------------------------------------------------
        # Accuracy
        # --------------------------------------------------

        accuracy = compute_accuracy(
            predictions=predictions,
            labels=labels,
        )

        print(
            f"Accuracy: "
            f"{accuracy:.6f}"
        )

        # --------------------------------------------------
        # 3. Save cache
        # --------------------------------------------------

        print(
            "[3/3] Saving prediction cache..."
        )

        save_prediction_cache(
            output_path=output_path,
            probs=probs,
            predictions=predictions,
            labels=labels,
            accuracy=accuracy,
            model_path=model_path,
            dataset_name=dataset_name,
            architecture=architecture,
            augmentation=augmentation,
        )

        print(
            f"[DONE] Probability shape: "
            f"{probs.shape}"
        )

        print(
            f"[DONE] Prediction shape: "
            f"{predictions.shape}"
        )

        print(
            f"[SAVED] "
            f"{output_path}"
        )

        return "success"

    except Exception as e:

        print()
        print(
            f"[ERROR] Failed: "
            f"{relative_model_path}"
        )

        print(
            f"        "
            f"{type(e).__name__}: "
            f"{e}"
        )

        return "failed"

    finally:

        if model is not None:
            del model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==========================================================
# 13. Main
# ==========================================================

def main():

    print()
    print("=" * 70)
    print("RQ2 FUNCTION PREDICTION CACHE GENERATION")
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
        f"Folders         : "
        f"{list(RQ2_AUGMENTATIONS)}"
    )

    print(
        f"Batch size      : "
        f"{CACHE_BATCH_SIZE}"
    )

    print(
        f"Num workers     : "
        f"{NUM_WORKERS}"
    )

    print(
        f"Device          : "
        f"{DEVICE}"
    )

    print()
    print(
        "Scanning ALL registered datasets and architectures, "
        "using ONLY aug1/aug2 ..."
    )

    jobs = discover_rq2_model_jobs()

    # ======================================================
    # Discovery summary
    # ======================================================

    dataset_counts = {}
    group_counts = {}

    for job in jobs:

        dataset_name = job[
            "dataset_name"
        ]

        architecture = job[
            "architecture"
        ]

        augmentation = job[
            "augmentation"
        ]

        dataset_counts[
            dataset_name
        ] = (
            dataset_counts.get(
                dataset_name,
                0,
            )
            + 1
        )

        key = (
            dataset_name,
            architecture,
            augmentation,
        )

        group_counts[
            key
        ] = (
            group_counts.get(
                key,
                0,
            )
            + 1
        )

    print()
    print("=" * 70)
    print("DISCOVERY SUMMARY")
    print("=" * 70)

    print(
        f"Total RQ2 checkpoints: "
        f"{len(jobs)}"
    )

    print()
    print("By dataset:")

    for dataset_name, count in sorted(
        dataset_counts.items()
    ):

        print(
            f"  {dataset_name}: "
            f"{count}"
        )

    print()
    print(
        "By dataset / architecture / augmentation:"
    )

    for (
        dataset_name,
        architecture,
        augmentation,
    ), count in sorted(
        group_counts.items()
    ):

        print(
            f"  {dataset_name} / "
            f"{architecture} / "
            f"{augmentation}: "
            f"{count}"
        )

    print("=" * 70)

    # ======================================================
    # Group jobs by (dataset, architecture)
    # ======================================================

    jobs_by_group = {}

    for job in jobs:

        group_key = (
            job["dataset_name"],
            job["architecture"],
        )

        jobs_by_group.setdefault(
            group_key,
            [],
        ).append(job)

    total_success = 0
    total_skipped = 0
    total_failed = 0

    all_failed_models = []

    # ======================================================
    # Process one (dataset, architecture) group at a time
    # ======================================================

    for (
        dataset_name,
        architecture,
    ) in sorted(
        jobs_by_group
    ):

        group_jobs = jobs_by_group[
            (
                dataset_name,
                architecture,
            )
        ]

        print()
        print("=" * 70)
        print(
            f"GROUP        : "
            f"{dataset_name} / "
            f"{architecture}"
        )
        print(
            f"Models       : "
            f"{len(group_jobs)}"
        )
        print("=" * 70)

        if dataset_name not in DEFAULT_SPLIT:

            print(
                "[ERROR] No DEFAULT_SPLIT "
                f"configured for: {dataset_name}"
            )

            total_failed += len(
                group_jobs
            )

            for job in group_jobs:

                all_failed_models.append(
                    str(
                        job[
                            "model_path"
                        ].relative_to(
                            MODEL_ROOT
                        )
                    )
                )

            continue

        split = DEFAULT_SPLIT[
            dataset_name
        ]

        preprocessing = (
            describe_preprocessing(
                dataset_name,
                architecture,
            )
        )

        print(
            f"Evaluation split : {split}"
        )

        print(
            f"Preprocessing    : "
            f"{preprocessing}"
        )

        print(
            f"Requested batch  : "
            f"{CACHE_BATCH_SIZE}"
        )

        print(
            "Loading architecture-aware "
            "evaluation dataset..."
        )

        data_loader = None

        try:

            data_loader = load_dataset(
                dataset_name=dataset_name,
                architecture=architecture,
                split=split,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=PIN_MEMORY,
                batch_size=CACHE_BATCH_SIZE,
            )

            actual_batch_size = getattr(
                data_loader,
                "batch_size",
                None,
            )

            print(
                f"Actual batch     : "
                f"{actual_batch_size}"
            )

            print(
                f"Evaluation size  : "
                f"{len(data_loader.dataset)}"
            )

            for index, job in enumerate(
                group_jobs,
                start=1,
            ):

                print()
                print(
                    f">>> GROUP MODEL "
                    f"{index}/"
                    f"{len(group_jobs)}"
                )

                result = process_one_model(
                    model_path=job[
                        "model_path"
                    ],
                    dataset_name=job[
                        "dataset_name"
                    ],
                    architecture=job[
                        "architecture"
                    ],
                    augmentation=job[
                        "augmentation"
                    ],
                    data_loader=data_loader,
                )

                if result == "success":
                    total_success += 1

                elif result == "skipped":
                    total_skipped += 1

                else:
                    total_failed += 1

                    all_failed_models.append(
                        str(
                            job[
                                "model_path"
                            ].relative_to(
                                MODEL_ROOT
                            )
                        )
                    )

        except Exception as e:

            print()
            print(
                "[ERROR] Could not build/process "
                "dataset-architecture group:"
            )

            print(
                f"        "
                f"{dataset_name} / "
                f"{architecture}"
            )

            print(
                f"        "
                f"{type(e).__name__}: "
                f"{e}"
            )

            total_failed += len(
                group_jobs
            )

            for job in group_jobs:

                rel = str(
                    job[
                        "model_path"
                    ].relative_to(
                        MODEL_ROOT
                    )
                )

                if rel not in all_failed_models:
                    all_failed_models.append(
                        rel
                    )

        finally:

            if data_loader is not None:
                del data_loader

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ======================================================
    # Final summary
    # ======================================================

    print()
    print("=" * 70)

    print(
        "ALL RQ2 FUNCTION PREDICTION "
        "CACHE GENERATION FINISHED"
    )

    print("=" * 70)

    print(
        f"Total   : "
        f"{len(jobs)}"
    )

    print(
        f"Success : "
        f"{total_success}"
    )

    print(
        f"Skipped : "
        f"{total_skipped}"
    )

    print(
        f"Failed  : "
        f"{total_failed}"
    )

    if all_failed_models:

        print()
        print(
            "Failed models:"
        )

        for path in all_failed_models:

            print(
                f"  - {path}"
            )

    print("=" * 70)


if __name__ == "__main__":

    main()
