"""
RQ4 Common-Corruption Prediction Cache Generation

Purpose
-------
Evaluate the existing normally trained model library on common-corruption
test sets, and cache model predictions for later RQ4 functional-similarity
analysis.

IMPORTANT TERMINOLOGY
---------------------
This script uses "corruption" exclusively for INPUT/DATASET corruption
(e.g. Gaussian noise, motion blur, fog, JPEG compression).

It does NOT process the RQ2 "corrupt" model folders, which contain models
trained using corrupted labels.

Model inclusion rules
---------------------
Only models satisfying ALL of the following are processed:

1. Dataset is one of:
       cifar10
       cifar100
       tinyimagenet

2. Model is under:
       aug1
       aug2

3. Checkpoint filename is EXACTLY:
       final.pth

Therefore:
- RQ2 label-corrupt models are excluded.
- snapshots are excluded.
- checkpoints outside aug1/aug2 are excluded.
- all unrelated model folders are excluded.

Corruption protocol
-------------------
Datasets:
    CIFAR-10-C
    CIFAR-100-C
    Tiny-ImageNet-C

Corruptions:
    gaussian_noise
    motion_blur
    fog
    jpeg_compression

Severities:
    1, 2, 3, 4, 5

CIFAR-C format
--------------
Each corruption .npy has shape:

    (50000, 32, 32, 3)

organized as five consecutive 10,000-image severity blocks:

    severity 1 -> [0:10000]
    severity 2 -> [10000:20000]
    severity 3 -> [20000:30000]
    severity 4 -> [30000:40000]
    severity 5 -> [40000:50000]

labels.npy has shape (50000,), with the corresponding repeated labels.

Preprocessing exactly follows the historical clean project loaders:

    CIFAR-10:
        HWC uint8 -> CHW float32 -> /255.0

    CIFAR-100:
        HWC uint8 -> CHW float32 -> /255.0

No additional CIFAR normalization is introduced.

Tiny-ImageNet-C format
----------------------
Directory structure:

    <corruption>/
        <severity>/
            <WNID>/
                *.JPEG

The clean TinyImageNet loader and Tiny-ImageNet-C were verified to use
exactly the same sorted WNID -> class-index mapping.

Architecture-aware preprocessing:

    ResNet50:
        Resize -> ToTensor

    ViT-Tiny:
        Resize -> ToTensor -> ImageNet Normalize

Cache output
------------
Root:

    <workspace>/saved_predictions/rq4_corruption

Structure:

    <dataset>/
        <corruption>/
            severity<1-5>/
                <architecture>/
                    <augmentation>/
                        <model_id>/
                            final_predictions.npz

Each cache stores:

    probs
    predictions
    labels
    accuracy

plus metadata describing:
    dataset
    architecture
    augmentation
    model_id
    corruption
    severity
    preprocessing
    model_path
    source_path
    batch_size

Incremental behavior
--------------------
Existing cache files are skipped BEFORE loading the model.

Therefore the script can safely be interrupted and restarted.
Completed:
    (dataset, corruption, severity, model)
jobs will not be recomputed.
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path

import gc
import numpy as np
import torch

from PIL import Image

from torch.utils.data import (
    Dataset,
    DataLoader,
)

from torchvision import transforms

from models.loader import load_model_from_path


# ==========================================================
# 1. Global paths
# ==========================================================

MODEL_ROOT = Path(
    legacy_path('saved_models')
)

DATASET_ROOT = Path(
    legacy_path('datasets')
)

PREDICTION_ROOT = Path(
    legacy_path('saved_predictions/rq4_corruption')
)


# ==========================================================
# 2. RQ4 datasets
# ==========================================================

RQ4_DATASETS = (
    "cifar10",
    "cifar100",
    "tinyimagenet",
)


CORRUPTION_DATA_ROOTS = {

    "cifar10":
        DATASET_ROOT / "cifar10c",

    "cifar100":
        DATASET_ROOT / "cifar100c",

    "tinyimagenet":
        DATASET_ROOT / "tinyimagenetc",

}


# ==========================================================
# 3. Model folders
# ==========================================================

RQ4_AUGMENTATIONS = (
    "aug1",
    "aug2",
)


# ==========================================================
# 4. Corruption protocol
# ==========================================================

CORRUPTIONS = (
    "gaussian_noise",
    "motion_blur",
    "fog",
    "jpeg_compression",
)


SEVERITIES = (
    1,
    2,
    3,
    4,
    5,
)


# ==========================================================
# 5. Loader configuration
# ==========================================================

CACHE_BATCH_SIZE = 256

NUM_WORKERS = 4

PIN_MEMORY = True

CACHE_VERSION = "2026-09-29-architecture-aware-v2"


# ==========================================================
# 6. Device
# ==========================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ==========================================================
# 7. TinyImageNet configuration
# ==========================================================

TINYIMAGENET_CLEAN_ROOT = (
    DATASET_ROOT / "tinyimagenet"
)

TINYIMAGENET_WNIDS_FILE = (
    TINYIMAGENET_CLEAN_ROOT
    / "wnids.txt"
)


IMAGENET_MEAN = (
    0.485,
    0.456,
    0.406,
)

IMAGENET_STD = (
    0.229,
    0.224,
    0.225,
)


# ==========================================================
# 8. Global path checks
# ==========================================================

if not MODEL_ROOT.exists():

    raise FileNotFoundError(
        f"Model root does not exist:\n"
        f"{MODEL_ROOT}"
    )


for dataset_name in RQ4_DATASETS:

    corruption_root = (
        CORRUPTION_DATA_ROOTS[
            dataset_name
        ]
    )

    if not corruption_root.exists():

        raise FileNotFoundError(
            "Corruption dataset root "
            "does not exist:\n"
            f"{corruption_root}"
        )


PREDICTION_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ==========================================================
# 9. Preprocessing description
# ==========================================================

def describe_preprocessing(
    dataset_name: str,
    architecture: str,
):
    """
    Human-readable preprocessing description.
    """

    if dataset_name in {
        "cifar10",
        "cifar100",
    }:

        return (
            "HWC uint8 -> CHW float32 -> /255.0"
        )

    if (
        dataset_name == "tinyimagenet"
        and architecture == "vit_tiny"
    ):

        return (
            "Resize -> ToTensor -> "
            "ImageNet Normalize"
        )

    if dataset_name == "tinyimagenet":

        return (
            "Resize -> ToTensor"
        )

    raise ValueError(
        f"Unsupported dataset: {dataset_name}"
    )


# ==========================================================
# 10. Discover EXACT RQ4 final models
# ==========================================================

def discover_rq4_model_jobs():
    """
    Discover ONLY:

        MODEL_ROOT/
            cifar10|cifar100|tinyimagenet/
                <architecture>/
                    aug1|aug2/
                        **/final.pth

    No other checkpoints or folders are accepted.
    """

    jobs = []

    for dataset_name in RQ4_DATASETS:

        dataset_dir = (
            MODEL_ROOT
            / dataset_name
        )

        if not dataset_dir.is_dir():

            print(
                "[WARNING] Missing model dataset "
                f"directory: {dataset_dir}"
            )

            continue

        architecture_dirs = sorted(
            path
            for path in dataset_dir.iterdir()
            if path.is_dir()
        )

        for architecture_dir in architecture_dirs:

            architecture = (
                architecture_dir.name
            )

            for augmentation in RQ4_AUGMENTATIONS:

                aug_dir = (
                    architecture_dir
                    / augmentation
                )

                if not aug_dir.is_dir():
                    continue

                # ------------------------------------------
                # ONLY final.pth
                # ------------------------------------------

                model_files = sorted(
                    aug_dir.rglob(
                        "final.pth"
                    )
                )

                for model_path in model_files:

                    # Explicit second safety check.
                    if model_path.name != "final.pth":
                        continue

                    # Model ID is normally model1/model2/model3.
                    model_id = (
                        model_path.parent.name
                    )

                    jobs.append(
                        {
                            "dataset_name":
                                dataset_name,

                            "architecture":
                                architecture,

                            "augmentation":
                                augmentation,

                            "model_id":
                                model_id,

                            "model_path":
                                model_path,
                        }
                    )

    return jobs


# ==========================================================
# 11. Output path
# ==========================================================

def get_output_path(
    dataset_name: str,
    corruption: str,
    severity: int,
    architecture: str,
    augmentation: str,
    model_id: str,
):
    """
    RQ4 cache structure:

        rq4_corruption/
            dataset/
                corruption/
                    severityN/
                        architecture/
                            augmentation/
                                model_id/
                                    final_predictions.npz
    """

    return (
        PREDICTION_ROOT
        / dataset_name
        / corruption
        / f"severity{severity}"
        / architecture
        / augmentation
        / model_id
        / "final_predictions.npz"
    )


# ==========================================================
# 12. CIFAR-C Dataset
# ==========================================================

class CIFARCorruptionDataset(Dataset):
    """
    Dataset wrapper for one:

        CIFAR-C corruption
        +
        severity

    Images are stored in HWC uint8 format.

    Output preprocessing exactly matches the historical
    CIFAR-10 / CIFAR-100 project loaders:

        HWC uint8
            ->
        CHW float32
            ->
        /255.0
    """

    def __init__(
        self,
        corruption_path: Path,
        labels_path: Path,
        severity: int,
    ):

        if severity not in SEVERITIES:

            raise ValueError(
                f"Invalid severity: {severity}"
            )

        if not corruption_path.exists():

            raise FileNotFoundError(
                f"Missing corruption file:\n"
                f"{corruption_path}"
            )

        if not labels_path.exists():

            raise FileNotFoundError(
                f"Missing label file:\n"
                f"{labels_path}"
            )

        # ----------------------------------------------
        # Memory-map the source arrays.
        # ----------------------------------------------

        images = np.load(
            corruption_path,
            mmap_mode="r",
        )

        labels = np.load(
            labels_path,
            mmap_mode="r",
        )

        # ----------------------------------------------
        # Strict structural checks
        # ----------------------------------------------

        expected_image_shape = (
            50000,
            32,
            32,
            3,
        )

        if images.shape != expected_image_shape:

            raise ValueError(
                "Unexpected CIFAR-C image shape: "
                f"{images.shape}; expected "
                f"{expected_image_shape}"
            )

        if labels.shape != (50000,):

            raise ValueError(
                "Unexpected CIFAR-C label shape: "
                f"{labels.shape}; expected "
                "(50000,)"
            )

        # ----------------------------------------------
        # Select severity block.
        #
        # severity 1 -> 0:10000
        # severity 2 -> 10000:20000
        # ...
        # severity 5 -> 40000:50000
        # ----------------------------------------------

        start = (
            severity - 1
        ) * 10000

        end = (
            severity
        ) * 10000

        self.images = images[
            start:end
        ]

        self.labels = labels[
            start:end
        ]

        self.corruption_path = (
            corruption_path
        )

        self.labels_path = (
            labels_path
        )

        self.severity = severity

    def __len__(self):

        return 10000

    def __getitem__(
        self,
        index,
    ):

        # Copy avoids warnings caused by converting a
        # read-only memory-mapped NumPy view to torch.
        image = np.array(
            self.images[index],
            dtype=np.float32,
            copy=True,
        )

        # HWC -> CHW
        image = np.transpose(
            image,
            (2, 0, 1),
        )

        image /= 255.0

        image = torch.from_numpy(
            image
        )

        label = int(
            self.labels[index]
        )

        return (
            image,
            label,
        )


# ==========================================================
# 13. Load TinyImageNet clean class mapping
# ==========================================================

def load_tinyimagenet_class_mapping():
    """
    Reproduce the exact class mapping used by the clean
    TinyImageNet project loader:

        sorted(wnids) -> 0...199
    """

    if not TINYIMAGENET_WNIDS_FILE.exists():

        raise FileNotFoundError(
            "TinyImageNet wnids.txt not found:\n"
            f"{TINYIMAGENET_WNIDS_FILE}"
        )

    with open(
        TINYIMAGENET_WNIDS_FILE,
        "r",
    ) as f:

        wnids = [
            line.strip()
            for line in f
            if line.strip()
        ]

    wnids = sorted(
        wnids
    )

    if len(wnids) != 200:

        raise ValueError(
            "Expected 200 TinyImageNet classes, "
            f"found {len(wnids)}"
        )

    if len(set(wnids)) != 200:

        raise ValueError(
            "Duplicate WNIDs found in "
            "TinyImageNet wnids.txt"
        )

    return {
        wnid: idx
        for idx, wnid in enumerate(
            wnids
        )
    }


TINYIMAGENET_CLASS_TO_IDX = (
    load_tinyimagenet_class_mapping()
)


# ==========================================================
# 14. TinyImageNet-C transform
# ==========================================================

def build_tinyimagenet_transform(
    architecture: str,
):
    """
    Exactly reproduce the historical project preprocessing.

    CNN / ResNet50:
        Resize -> ToTensor

    ViT-Tiny:
        Resize -> ToTensor -> ImageNet Normalize
    """

    transform_steps = [

        transforms.Resize(
            (
                64,
                64,
            )
        ),

        transforms.ToTensor(),

    ]

    if architecture == "vit_tiny":

        transform_steps.append(
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            )
        )

    return transforms.Compose(
        transform_steps
    )


# ==========================================================
# 15. TinyImageNet-C Dataset
# ==========================================================

class TinyImageNetCorruptionDataset(
    Dataset
):
    """
    Dataset for one Tiny-ImageNet-C:

        corruption
        +
        severity

    Expected structure:

        root/
            corruption/
                severity/
                    WNID/
                        *.JPEG
    """

    IMAGE_EXTENSIONS = {
        ".jpeg",
        ".jpg",
        ".png",
    }

    def __init__(
        self,
        condition_root: Path,
        architecture: str,
    ):

        if not condition_root.is_dir():

            raise FileNotFoundError(
                "TinyImageNet-C condition "
                "directory not found:\n"
                f"{condition_root}"
            )

        self.condition_root = (
            condition_root
        )

        self.architecture = (
            architecture
        )

        self.transform = (
            build_tinyimagenet_transform(
                architecture=architecture,
            )
        )

        # ----------------------------------------------
        # Verify class folders
        # ----------------------------------------------

        class_folders = sorted(
            path.name
            for path in condition_root.iterdir()
            if path.is_dir()
        )

        expected_classes = sorted(
            TINYIMAGENET_CLASS_TO_IDX.keys()
        )

        if class_folders != expected_classes:

            missing = sorted(
                set(expected_classes)
                - set(class_folders)
            )

            extra = sorted(
                set(class_folders)
                - set(expected_classes)
            )

            raise ValueError(
                "TinyImageNet-C class mapping "
                "does not match clean TinyImageNet.\n"
                f"Missing: {missing}\n"
                f"Extra: {extra}"
            )

        # ----------------------------------------------
        # Build deterministic sample list.
        # ----------------------------------------------

        self.samples = []

        for wnid in expected_classes:

            class_dir = (
                condition_root
                / wnid
            )

            label = (
                TINYIMAGENET_CLASS_TO_IDX[
                    wnid
                ]
            )

            image_paths = sorted(
                path
                for path in class_dir.iterdir()
                if (
                    path.is_file()
                    and path.suffix.lower()
                    in self.IMAGE_EXTENSIONS
                )
            )

            for image_path in image_paths:

                self.samples.append(
                    (
                        image_path,
                        label,
                    )
                )

        if len(self.samples) != 10000:

            raise ValueError(
                "Expected 10,000 images for "
                "one TinyImageNet-C condition, "
                f"found {len(self.samples)} in:\n"
                f"{condition_root}"
            )

    def __len__(self):

        return len(
            self.samples
        )

    def __getitem__(
        self,
        index,
    ):

        image_path, label = (
            self.samples[index]
        )

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )

            image = self.transform(
                image
            )

        return (
            image,
            label,
        )


# ==========================================================
# 16. Build corruption DataLoader
# ==========================================================

def build_corruption_loader(
    dataset_name: str,
    architecture: str,
    corruption: str,
    severity: int,
):
    """
    Build one deterministic RQ4 corruption DataLoader.
    """

    if dataset_name not in RQ4_DATASETS:

        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    if corruption not in CORRUPTIONS:

        raise ValueError(
            f"Unsupported corruption: {corruption}"
        )

    if severity not in SEVERITIES:

        raise ValueError(
            f"Unsupported severity: {severity}"
        )

    corruption_root = (
        CORRUPTION_DATA_ROOTS[
            dataset_name
        ]
    )

    # --------------------------------------------------
    # CIFAR-C
    # --------------------------------------------------

    if dataset_name in {
        "cifar10",
        "cifar100",
    }:

        corruption_path = (
            corruption_root
            / f"{corruption}.npy"
        )

        labels_path = (
            corruption_root
            / "labels.npy"
        )

        dataset = (
            CIFARCorruptionDataset(
                corruption_path=
                    corruption_path,

                labels_path=
                    labels_path,

                severity=
                    severity,
            )
        )

        source_path = (
            corruption_path
        )

    # --------------------------------------------------
    # TinyImageNet-C
    # --------------------------------------------------

    elif dataset_name == "tinyimagenet":

        condition_root = (
            corruption_root
            / corruption
            / str(severity)
        )

        dataset = (
            TinyImageNetCorruptionDataset(
                condition_root=
                    condition_root,

                architecture=
                    architecture,
            )
        )

        source_path = (
            condition_root
        )

    else:

        raise ValueError(
            f"Unsupported dataset: {dataset_name}"
        )

    loader = DataLoader(
        dataset,
        batch_size=CACHE_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    return (
        loader,
        source_path,
    )


# ==========================================================
# 17. Prediction inference
# ==========================================================

@torch.no_grad()
def predict_model(
    model,
    data_loader,
    device,
):
    """
    Run one model over one complete corruption condition.

    Returns
    -------
    probs:
        shape (N, C)

    predictions:
        shape (N,)

    labels:
        shape (N,)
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
# 18. Accuracy
# ==========================================================

def compute_accuracy(
    predictions,
    labels,
):
    """
    Classification accuracy in [0, 1].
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
# 19. Save cache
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
    model_id: str,
    corruption: str,
    severity: int,
    source_path: Path,
):
    """
    Save prediction arrays and RQ4 metadata.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,

        # ----------------------------------------------
        # Core fields compatible with previous caches
        # ----------------------------------------------

        probs=probs,

        predictions=predictions,

        labels=labels,

        accuracy=np.float32(
            accuracy
        ),

        # ----------------------------------------------
        # Model metadata
        # ----------------------------------------------

        dataset=dataset_name,

        architecture=architecture,

        augmentation=augmentation,

        model_id=model_id,

        model_path=str(
            model_path
        ),

        # ----------------------------------------------
        # RQ4 input-corruption metadata
        # ----------------------------------------------

        corruption=corruption,

        severity=np.int32(
            severity
        ),

        source_path=str(
            source_path
        ),

        # Explicitly distinguish this from RQ2 label
        # corruption.
        corruption_scope=(
            "input_dataset_corruption"
        ),

        # ----------------------------------------------
        # Preprocessing metadata
        # ----------------------------------------------

        preprocessing=(
            describe_preprocessing(
                dataset_name=
                    dataset_name,

                architecture=
                    architecture,
            )
        ),

        batch_size=np.int32(
            CACHE_BATCH_SIZE
        ),

        cache_version=CACHE_VERSION,
    )


# ==========================================================
# 20. Process one model / condition
# ==========================================================

def process_one_job(
    job,
    corruption: str,
    severity: int,
    data_loader,
    source_path: Path,
):
    """
    Generate one cache for:

        model
        x
        corruption
        x
        severity

    Existing output is skipped BEFORE model loading.
    """

    dataset_name = (
        job["dataset_name"]
    )

    architecture = (
        job["architecture"]
    )

    augmentation = (
        job["augmentation"]
    )

    model_id = (
        job["model_id"]
    )

    model_path = (
        job["model_path"]
    )

    output_path = (
        get_output_path(
            dataset_name=
                dataset_name,

            corruption=
                corruption,

            severity=
                severity,

            architecture=
                architecture,

            augmentation=
                augmentation,

            model_id=
                model_id,
        )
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

    # --------------------------------------------------
    # Incremental skip
    # --------------------------------------------------

    if output_path.exists():

        print(
            f"[SKIP] "
            f"{relative_output_path}"
        )

        return "skipped"

    print()
    print("=" * 78)

    print(
        f"Model        : "
        f"{relative_model_path}"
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
        f"Model ID     : "
        f"{model_id}"
    )

    print(
        f"Corruption   : "
        f"{corruption}"
    )

    print(
        f"Severity     : "
        f"{severity}"
    )

    print(
        f"Source       : "
        f"{source_path}"
    )

    print(
        f"Output       : "
        f"{relative_output_path}"
    )

    print("=" * 78)

    model = None

    try:

        # --------------------------------------------------
        # 1. Load model
        # --------------------------------------------------

        print(
            "[1/3] Loading model..."
        )

        model = load_model_from_path(
            dataset_name=
                dataset_name,

            architecture=
                architecture,

            checkpoint_path=
                str(model_path),

            device=
                DEVICE,
        )

        # --------------------------------------------------
        # 2. Forward inference
        # --------------------------------------------------

        print(
            "[2/3] Running corruption inference..."
        )

        (
            probs,
            predictions,
            labels,
        ) = predict_model(
            model=
                model,

            data_loader=
                data_loader,

            device=
                DEVICE,
        )

        # --------------------------------------------------
        # Sanity checks
        # --------------------------------------------------

        if probs.ndim != 2:

            raise ValueError(
                "Expected 2D probability matrix, "
                f"got {probs.shape}"
            )

        if not np.isfinite(probs).all():

            raise ValueError(
                "Probability matrix contains NaN or Inf."
            )

        row_sums = probs.sum(axis=1)

        if not np.allclose(
            row_sums,
            1.0,
            atol=1e-4,
            rtol=1e-4,
        ):

            raise ValueError(
                "Probability rows do not sum to 1 "
                "within tolerance."
            )

        if probs.shape[0] != 10000:

            raise ValueError(
                "Expected 10,000 samples, "
                f"got {probs.shape[0]}"
            )

        if labels.shape != (10000,):

            raise ValueError(
                "Expected labels shape "
                f"(10000,), got {labels.shape}"
            )

        if predictions.shape != (10000,):

            raise ValueError(
                "Expected predictions shape "
                f"(10000,), got "
                f"{predictions.shape}"
            )

        # --------------------------------------------------
        # Accuracy
        # --------------------------------------------------

        accuracy = compute_accuracy(
            predictions=
                predictions,

            labels=
                labels,
        )

        print(
            f"Accuracy     : "
            f"{accuracy:.6f}"
        )

        print(
            f"Prob shape   : "
            f"{probs.shape}"
        )

        # --------------------------------------------------
        # 3. Save
        # --------------------------------------------------

        print(
            "[3/3] Saving prediction cache..."
        )

        save_prediction_cache(
            output_path=
                output_path,

            probs=
                probs,

            predictions=
                predictions,

            labels=
                labels,

            accuracy=
                accuracy,

            model_path=
                model_path,

            dataset_name=
                dataset_name,

            architecture=
                architecture,

            augmentation=
                augmentation,

            model_id=
                model_id,

            corruption=
                corruption,

            severity=
                severity,

            source_path=
                source_path,
        )

        print(
            f"[SAVED] "
            f"{output_path}"
        )

        return "success"

    except Exception as e:

        print()
        print(
            "[ERROR] Job failed"
        )

        print(
            f"        Model      : "
            f"{relative_model_path}"
        )

        print(
            f"        Corruption : "
            f"{corruption}"
        )

        print(
            f"        Severity   : "
            f"{severity}"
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
# 21. Main
# ==========================================================

def main():

    print()
    print("=" * 78)
    print("RQ4 COMMON-CORRUPTION PREDICTION CACHE")
    print("=" * 78)

    print(
        f"Model root      : "
        f"{MODEL_ROOT}"
    )

    print(
        f"Prediction root : "
        f"{PREDICTION_ROOT}"
    )

    print(
        f"Datasets        : "
        f"{list(RQ4_DATASETS)}"
    )

    print(
        f"Model folders   : "
        f"{list(RQ4_AUGMENTATIONS)}"
    )

    print(
        "Checkpoint      : "
        "final.pth ONLY"
    )

    print(
        f"Corruptions     : "
        f"{list(CORRUPTIONS)}"
    )

    print(
        f"Severities      : "
        f"{list(SEVERITIES)}"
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

    # ======================================================
    # Discover models
    # ======================================================

    print()
    print(
        "Scanning models..."
    )

    jobs = (
        discover_rq4_model_jobs()
    )

    if not jobs:

        raise RuntimeError(
            "No eligible RQ4 models found."
        )

    # ======================================================
    # Discovery summary
    # ======================================================

    dataset_counts = {}
    group_counts = {}

    for job in jobs:

        dataset_name = (
            job["dataset_name"]
        )

        architecture = (
            job["architecture"]
        )

        augmentation = (
            job["augmentation"]
        )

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
    print("=" * 78)
    print("MODEL DISCOVERY SUMMARY")
    print("=" * 78)

    print(
        f"Eligible final models: "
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

    print()
    print(
        "Expected corruption conditions "
        "per model: "
        f"{len(CORRUPTIONS) * len(SEVERITIES)}"
    )

    print(
        "Total expected model-condition jobs: "
        f"{len(jobs) * len(CORRUPTIONS) * len(SEVERITIES)}"
    )

    print("=" * 78)

    # ======================================================
    # Group by dataset + architecture
    #
    # This is important because TinyImageNet preprocessing
    # depends on architecture.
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
        ).append(
            job
        )

    total_success = 0
    total_skipped = 0
    total_failed = 0

    failed_jobs = []

    # ======================================================
    # Process groups
    # ======================================================

    for (
        dataset_name,
        architecture,
    ) in sorted(
        jobs_by_group
    ):

        group_jobs = (
            jobs_by_group[
                (
                    dataset_name,
                    architecture,
                )
            ]
        )

        print()
        print("#" * 78)

        print(
            f"GROUP: "
            f"{dataset_name} / "
            f"{architecture}"
        )

        print(
            f"Models in group: "
            f"{len(group_jobs)}"
        )

        print(
            f"Preprocessing: "
            f"{describe_preprocessing(dataset_name, architecture)}"
        )

        print("#" * 78)

        # ==================================================
        # corruption x severity
        # ==================================================

        for corruption in CORRUPTIONS:

            for severity in SEVERITIES:

                print()
                print("-" * 78)

                print(
                    f"CONDITION: "
                    f"{dataset_name} / "
                    f"{architecture} / "
                    f"{corruption} / "
                    f"severity{severity}"
                )

                print("-" * 78)

                # ------------------------------------------
                # Check whether every model in this group
                # already has its cache.
                #
                # If yes, do not even build the dataset.
                # ------------------------------------------

                pending_jobs = []

                for job in group_jobs:

                    output_path = (
                        get_output_path(
                            dataset_name=
                                dataset_name,

                            corruption=
                                corruption,

                            severity=
                                severity,

                            architecture=
                                architecture,

                            augmentation=
                                job[
                                    "augmentation"
                                ],

                            model_id=
                                job[
                                    "model_id"
                                ],
                        )
                    )

                    if output_path.exists():

                        total_skipped += 1

                        print(
                            f"[SKIP EXISTING] "
                            f"{output_path.relative_to(PREDICTION_ROOT)}"
                        )

                    else:

                        pending_jobs.append(
                            job
                        )

                if not pending_jobs:

                    print(
                        "[CONDITION COMPLETE] "
                        "All model caches already exist."
                    )

                    continue

                # ------------------------------------------
                # Build loader ONCE for this condition.
                # Reuse it for all pending models.
                # ------------------------------------------

                data_loader = None

                try:

                    print(
                        "Building corruption "
                        "DataLoader..."
                    )

                    (
                        data_loader,
                        source_path,
                    ) = build_corruption_loader(
                        dataset_name=
                            dataset_name,

                        architecture=
                            architecture,

                        corruption=
                            corruption,

                        severity=
                            severity,
                    )

                    print(
                        f"Evaluation size : "
                        f"{len(data_loader.dataset)}"
                    )

                    print(
                        f"Actual batch    : "
                        f"{data_loader.batch_size}"
                    )

                    print(
                        f"Pending models  : "
                        f"{len(pending_jobs)}"
                    )

                    # --------------------------------------
                    # Run every pending model
                    # --------------------------------------

                    for index, job in enumerate(
                        pending_jobs,
                        start=1,
                    ):

                        print()
                        print(
                            f">>> CONDITION MODEL "
                            f"{index}/"
                            f"{len(pending_jobs)}"
                        )

                        result = process_one_job(
                            job=
                                job,

                            corruption=
                                corruption,

                            severity=
                                severity,

                            data_loader=
                                data_loader,

                            source_path=
                                source_path,
                        )

                        if result == "success":

                            total_success += 1

                        elif result == "skipped":

                            # Normally handled earlier,
                            # retained as safety.
                            total_skipped += 1

                        else:

                            total_failed += 1

                            failed_jobs.append(
                                {
                                    "model":
                                        str(
                                            job[
                                                "model_path"
                                            ].relative_to(
                                                MODEL_ROOT
                                            )
                                        ),

                                    "corruption":
                                        corruption,

                                    "severity":
                                        severity,
                                }
                            )

                except Exception as e:

                    print()
                    print(
                        "[ERROR] Could not build/process "
                        "condition:"
                    )

                    print(
                        f"        Dataset      : "
                        f"{dataset_name}"
                    )

                    print(
                        f"        Architecture : "
                        f"{architecture}"
                    )

                    print(
                        f"        Corruption   : "
                        f"{corruption}"
                    )

                    print(
                        f"        Severity     : "
                        f"{severity}"
                    )

                    print(
                        f"        "
                        f"{type(e).__name__}: "
                        f"{e}"
                    )

                    # Every pending model for this
                    # condition is considered failed.
                    total_failed += len(
                        pending_jobs
                    )

                    for job in pending_jobs:

                        failed_jobs.append(
                            {
                                "model":
                                    str(
                                        job[
                                            "model_path"
                                        ].relative_to(
                                            MODEL_ROOT
                                        )
                                    ),

                                "corruption":
                                    corruption,

                                "severity":
                                    severity,
                            }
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

    expected_total = (
        len(jobs)
        * len(CORRUPTIONS)
        * len(SEVERITIES)
    )

    print()
    print("=" * 78)

    print(
        "RQ4 COMMON-CORRUPTION "
        "PREDICTION CACHE FINISHED"
    )

    print("=" * 78)

    print(
        f"Eligible models : "
        f"{len(jobs)}"
    )

    print(
        f"Conditions/model: "
        f"{len(CORRUPTIONS) * len(SEVERITIES)}"
    )

    print(
        f"Expected jobs   : "
        f"{expected_total}"
    )

    print(
        f"Success this run: "
        f"{total_success}"
    )

    print(
        f"Skipped existing: "
        f"{total_skipped}"
    )

    print(
        f"Failed          : "
        f"{total_failed}"
    )

    if failed_jobs:

        print()
        print(
            "FAILED JOBS:"
        )

        for failed in failed_jobs:

            print(
                "  - "
                f"{failed['model']} | "
                f"{failed['corruption']} | "
                f"severity{failed['severity']}"
            )

    print()
    print(
        f"Cache root:\n"
        f"{PREDICTION_ROOT}"
    )

    print("=" * 78)


if __name__ == "__main__":

    main()