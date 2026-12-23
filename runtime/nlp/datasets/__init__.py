"""
Dataset unified interface

Provide:
    load_dataset(dataset_name)

Return:
    torch.utils.data.DataLoader
"""


from datasets.cifar10 import get_dataloader as load_cifar10
from datasets.cifar100 import get_dataloader as load_cifar100
from datasets.tinyimagenet import get_dataloader as load_tinyimagenet
from datasets.caltech101 import get_dataloader as load_caltech101
from datasets.food101 import get_dataloader as load_food101



# ==========================================================
# Dataset Registry
# ==========================================================

DATASET_REGISTRY = {

    "cifar10": load_cifar10,

    "cifar100": load_cifar100,

    "tinyimagenet": load_tinyimagenet,

    "caltech101": load_caltech101,

    "food101": load_food101,

}



# ==========================================================
# Default Evaluation Split
# ==========================================================

"""
Define which split should be used for inference experiments.

For classification benchmarks:

CIFAR:
    test set

TinyImageNet:
    validation set
    (official test labels are unavailable)

Caltech101:
    dataset-specific split

Food101:
    test set
"""


DEFAULT_SPLIT = {

    "cifar10": "test",

    "cifar100": "test",

    "tinyimagenet": "val",

    "caltech101": "test",

    "food101": "test",

}



# ==========================================================
# Unified Dataset Loader
# ==========================================================


def load_dataset(
    dataset_name: str,
    split=None,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
):
    """
    Unified dataset loader.

    Args
    ----
    dataset_name:
        Dataset name.

    split:
        Dataset split.
        If None, use DEFAULT_SPLIT.

    shuffle:
        Whether shuffle dataloader.

    num_workers:
        DataLoader workers.

    pin_memory:
        CUDA acceleration option.

    Returns
    -------
    torch.utils.data.DataLoader
    """


    if dataset_name not in DATASET_REGISTRY:

        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )


    # ------------------------------------------------------
    # Use dataset-specific default split
    # ------------------------------------------------------

    if split is None:

        split = DEFAULT_SPLIT[dataset_name]


    loader_fn = DATASET_REGISTRY[dataset_name]


    return loader_fn(

        split=split,

        shuffle=shuffle,

        num_workers=num_workers,

        pin_memory=pin_memory,

    )