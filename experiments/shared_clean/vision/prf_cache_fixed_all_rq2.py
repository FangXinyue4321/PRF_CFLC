"""
RQ2 PRF Cache Generation

Final architecture-aware version.

Responsibilities
----------------
- Scan every registered dataset / architecture under saved_models.
- ONLY enter aug1 and aug2.
- Recursively find every .pth checkpoint.
- Build one deterministic evaluation DataLoader per
  (dataset, architecture) group.
- Use architecture-aware preprocessing through datasets.load_dataset().
- Automatically resolve the classifier parameter from each loaded model.
- Estimate PRF using the project's existing estimate_prf implementation.
- Mirror model paths under saved_prfs.
- Skip PRF caches that already exist.

Performance changes
-------------------
- Cache batch size is explicitly 256 where supported by the unified loader.
- DataLoaders are reused within each (dataset, architecture) group instead
  of being rebuilt for every checkpoint.
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path

import gc
import numpy as np
import torch

from models.loader import load_model_from_path
from analysis.prf import estimate_prf

from configs.perturbation_config import (
    ZERO_RATE,
    K,
)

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

PRF_ROOT = Path(
    legacy_path('saved_prfs')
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
# 5. Check paths
# ==========================================================

if not MODEL_ROOT.exists():

    raise FileNotFoundError(
        f"Model root does not exist:\n"
        f"{MODEL_ROOT}"
    )


PRF_ROOT.mkdir(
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

        saved_models/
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
                f"[WARNING] Dataset folder is not registered "
                f"in DATASET_REGISTRY and will be ignored: "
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
# 8. Automatically determine classifier parameter
# ==========================================================

def resolve_param_name(
    model,
    architecture: str,
):
    """
    Resolve the classifier weight directly from the loaded model.

    Known project conventions:
        ResNet      -> fc.weight
        VGG         -> fc.weight
        DenseNet    -> fc.weight
        ViT         -> head.weight
    """

    parameter_names = {
        name
        for name, _ in model.named_parameters()
    }

    preferred_candidates = []

    if architecture.startswith("vit"):

        preferred_candidates.extend(
            [
                "head.weight",
                "fc.weight",
            ]
        )

    else:

        preferred_candidates.extend(
            [
                "fc.weight",
                "head.weight",
            ]
        )

    preferred_candidates.extend(
        [
            "classifier.weight",
            "classifier.6.weight",
            "linear.weight",
        ]
    )

    for candidate in preferred_candidates:

        if candidate in parameter_names:
            return candidate

    suffix_candidates = []

    for name in parameter_names:

        lower_name = name.lower()

        if not name.endswith(".weight"):
            continue

        if (
            "classifier" in lower_name
            or lower_name.endswith(
                "head.weight"
            )
            or lower_name.endswith(
                "fc.weight"
            )
            or lower_name.endswith(
                "linear.weight"
            )
        ):

            suffix_candidates.append(
                name
            )

    suffix_candidates = sorted(
        suffix_candidates
    )

    if len(suffix_candidates) == 1:

        return suffix_candidates[0]

    available_tail = sorted(
        name
        for name in parameter_names
        if name.endswith(".weight")
    )[-20:]

    raise ValueError(
        "Could not automatically determine classifier parameter "
        f"for architecture '{architecture}'.\n"
        f"Candidate classifier-like parameters: "
        f"{suffix_candidates}\n"
        f"Last weight parameters in model: "
        f"{available_tail}"
    )


# ==========================================================
# 9. Mirrored PRF output path
# ==========================================================

def get_output_path(
    model_path: Path,
):
    """
    Mirror the full path below MODEL_ROOT into PRF_ROOT.
    """

    relative_path = (
        model_path.relative_to(
            MODEL_ROOT
        )
    )

    return (
        PRF_ROOT
        / relative_path.parent
        / f"{relative_path.stem}_prf.npz"
    )


# ==========================================================
# 10. Save PRF
# ==========================================================

def save_prf_cache(
    output_path: Path,
    prf: np.ndarray,
    model_path: Path,
    dataset_name: str,
    architecture: str,
    augmentation: str,
    param_name: str,
):
    """
    Save PRF and metadata.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,

        prf=prf,

        dataset=dataset_name,
        architecture=architecture,
        augmentation=augmentation,
        param_name=param_name,

        zero_rate=ZERO_RATE,
        K=K,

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
# 11. Process one checkpoint
# ==========================================================

def process_one_model(
    model_path: Path,
    dataset_name: str,
    architecture: str,
    augmentation: str,
    data_loader,
):
    """
    Process one RQ2 checkpoint.

    Existing PRF caches are skipped BEFORE loading the model.
    The DataLoader is supplied by the current
    (dataset, architecture) group and reused across checkpoints.
    """

    output_path = get_output_path(
        model_path
    )

    relative_model_path = (
        model_path.relative_to(
            MODEL_ROOT
        )
    )

    relative_output_path = (
        output_path.relative_to(
            PRF_ROOT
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

    print(
        f"K            : "
        f"{K}"
    )

    print(
        f"Zero rate    : "
        f"{ZERO_RATE}"
    )

    print("=" * 70)

    model = None

    try:

        # --------------------------------------------------
        # 1. Load model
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
        # 2. Resolve classifier parameter
        # --------------------------------------------------

        print(
            "[2/3] Resolving classifier parameter..."
        )

        param_name = resolve_param_name(
            model=model,
            architecture=architecture,
        )

        print(
            f"      Resolved layer: "
            f"{param_name}"
        )

        # --------------------------------------------------
        # 3. Estimate PRF
        # --------------------------------------------------

        print(
            "[3/3] Estimating PRF..."
        )

        prf = estimate_prf(
            model=model,
            data_loader=data_loader,
            param_name=param_name,
            K=K,
            zero_rate=ZERO_RATE,
            device=DEVICE,
        )

        if prf.ndim != 2:

            raise ValueError(
                "Expected PRF matrix with 2 dimensions, "
                f"got: {prf.shape}"
            )

        if not np.isfinite(prf).all():

            raise ValueError(
                "PRF matrix contains NaN or Inf."
            )

        expected_samples = len(data_loader.dataset)

        if prf.shape[0] != expected_samples:

            raise ValueError(
                "PRF / dataset sample-count mismatch: "
                f"{prf.shape[0]} vs {expected_samples}"
            )

        save_prf_cache(
            output_path=output_path,
            prf=prf,
            model_path=model_path,
            dataset_name=dataset_name,
            architecture=architecture,
            augmentation=augmentation,
            param_name=param_name,
        )

        print(
            f"[DONE] PRF shape: "
            f"{prf.shape}"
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
# 12. Main
# ==========================================================

def main():

    print()
    print("=" * 70)
    print("RQ2 PRF CACHE GENERATION")
    print("=" * 70)

    print(
        f"Model root : "
        f"{MODEL_ROOT}"
    )

    print(
        f"PRF root   : "
        f"{PRF_ROOT}"
    )

    print(
        f"Folders    : "
        f"{list(RQ2_AUGMENTATIONS)}"
    )

    print(
        f"K          : "
        f"{K}"
    )

    print(
        f"Zero rate  : "
        f"{ZERO_RATE}"
    )

    print(
        f"Batch size : "
        f"{CACHE_BATCH_SIZE}"
    )

    print(
        f"Num workers: "
        f"{NUM_WORKERS}"
    )

    print(
        f"Device     : "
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
    print(
        "By dataset:"
    )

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
    # Group by (dataset, architecture)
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

    failed_models = []

    # ======================================================
    # Process groups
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
                "[ERROR] No DEFAULT_SPLIT configured for: "
                f"{dataset_name}"
            )

            total_failed += len(
                group_jobs
            )

            for job in group_jobs:

                failed_models.append(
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
            f"Evaluation split : "
            f"{split}"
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

                    failed_models.append(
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

                if rel not in failed_models:
                    failed_models.append(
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
    print("RQ2 PRF CACHE GENERATION FINISHED")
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

    if failed_models:

        print()
        print(
            "Failed models:"
        )

        for path in failed_models:

            print(
                f"  - {path}"
            )

    print("=" * 70)


if __name__ == "__main__":

    main()
