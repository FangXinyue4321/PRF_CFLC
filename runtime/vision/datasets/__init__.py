"""
Dataset unified interface.

Provides:
    DATASET_REGISTRY
    DEFAULT_SPLIT
    load_dataset(...)

Architecture-aware preprocessing is currently required for:
    - TinyImageNet / ViT-Tiny
    - Food101 / ViT-Small

Other dataset loaders retain their existing behavior.
"""

from datasets.cifar10 import (
    get_dataloader as load_cifar10,
)

from datasets.cifar100 import (
    get_dataloader as load_cifar100,
)

from datasets.tinyimagenet import (
    get_dataloader as load_tinyimagenet,
)

from datasets.caltech101 import (
    get_dataloader as load_caltech101,
)

from datasets.food101 import (
    get_dataloader as load_food101,
)


# ==========================================================
# Dataset Registry
# ==========================================================

DATASET_REGISTRY = {

    "cifar10":
        load_cifar10,

    "cifar100":
        load_cifar100,

    "tinyimagenet":
        load_tinyimagenet,

    "caltech101":
        load_caltech101,

    "food101":
        load_food101,

}


# ==========================================================
# Default Evaluation Split
# ==========================================================

DEFAULT_SPLIT = {

    "cifar10":
        "test",

    "cifar100":
        "test",

    "tinyimagenet":
        "val",

    "caltech101":
        "test",

    "food101":
        "test",

}


# ==========================================================
# Default batch size for RQ2/RQ3 cache generation
# ==========================================================

DEFAULT_BATCH_SIZE = 256


# ==========================================================
# Unified Dataset Loader
# ==========================================================

def load_dataset(
    dataset_name: str,
    architecture=None,
    split=None,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    batch_size=DEFAULT_BATCH_SIZE,
):
    """
    Unified dataset loader.

    Parameters
    ----------
    dataset_name:
        Dataset name.

    architecture:
        Model architecture.

        This is forwarded to TinyImageNet and Food101 so that
        ViT models receive the preprocessing used during training.

    split:
        Dataset split.
        If None, use DEFAULT_SPLIT.

    shuffle:
        Whether to shuffle the DataLoader.

    num_workers:
        Number of DataLoader workers.

    pin_memory:
        CUDA host-memory pinning option.

    batch_size:
        Batch size used by loaders that expose an explicit
        batch_size argument. Default: 256.

    Returns
    -------
    torch.utils.data.DataLoader
    """

    if dataset_name not in DATASET_REGISTRY:

        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    if split is None:

        split = DEFAULT_SPLIT[
            dataset_name
        ]

    loader_fn = DATASET_REGISTRY[
        dataset_name
    ]

    # ------------------------------------------------------
    # Architecture-aware datasets
    # ------------------------------------------------------

    if dataset_name in {
        "tinyimagenet",
        "food101",
    }:

        return loader_fn(
            split=split,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            architecture=architecture,
            batch_size=batch_size,
        )

    # ------------------------------------------------------
    # Existing loaders
    # ------------------------------------------------------
    #
    # Do not force new arguments onto CIFAR / Caltech loaders.
    # This preserves compatibility with their current function
    # signatures and behavior.
    # ------------------------------------------------------

    return loader_fn(
        split=split,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
