"""
Food101 Dataset Loader

Responsibilities:
    - Load the official Food101 train / test split
    - Keep the existing default/CNN preprocessing unchanged
    - Apply ImageNet normalization for ViT-Small
    - Build DataLoader with configurable batch size

Important:
    Food101 ViT-Small models in this project were trained/evaluated with:
        Resize -> ToTensor -> ImageNet Normalize
"""

import os

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from configs.dataset_config import DATASETS
from configs.path_config import DATASET_ROOT


# ==========================================================
# Dataset Config
# ==========================================================

DATASET_NAME = "food101"

IMG_SIZE = DATASETS[DATASET_NAME]["img_size"]

# Explicit default requested for cache / evaluation speed.
DEFAULT_BATCH_SIZE = 256

DATA_DIR = os.path.join(
    DATASET_ROOT,
    DATASET_NAME,
)


# ==========================================================
# ImageNet normalization
# ==========================================================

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
# Dataset
# ==========================================================

class Food101Dataset(Dataset):

    def __init__(
        self,
        split="test",
        transform=None,
    ):

        self.transform = transform

        # --------------------------------------------------
        # Image root
        # --------------------------------------------------

        self.image_root = os.path.join(
            DATA_DIR,
            "images",
        )

        # --------------------------------------------------
        # Official split file
        # --------------------------------------------------

        if split == "train":

            split_file = os.path.join(
                DATA_DIR,
                "meta",
                "train.txt",
            )

        elif split == "test":

            split_file = os.path.join(
                DATA_DIR,
                "meta",
                "test.txt",
            )

        else:

            raise ValueError(
                f"Unsupported split: {split}"
            )

        # --------------------------------------------------
        # Class mapping
        # --------------------------------------------------

        classes_file = os.path.join(
            DATA_DIR,
            "meta",
            "classes.txt",
        )

        with open(
            classes_file,
            "r",
        ) as f:

            classes = [
                line.strip()
                for line in f
            ]

        self.class_to_idx = {
            class_name: idx
            for idx, class_name in enumerate(
                classes
            )
        }

        # --------------------------------------------------
        # Samples
        # --------------------------------------------------

        self.samples = []

        with open(
            split_file,
            "r",
        ) as f:

            lines = [
                line.strip()
                for line in f
            ]

        for line in lines:

            # Example:
            # apple_pie/1005649

            class_name = (
                line.split("/")[0]
            )

            image_path = os.path.join(
                self.image_root,
                line + ".jpg",
            )

            label = self.class_to_idx[
                class_name
            ]

            self.samples.append(
                (
                    image_path,
                    label,
                )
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

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )

        if self.transform is not None:

            image = self.transform(
                image
            )

        return (
            image,
            label,
        )


# ==========================================================
# Architecture-aware transforms
# ==========================================================

def build_transform(
    architecture=None,
):
    """
    Build deterministic preprocessing for cache generation.

    Parameters
    ----------
    architecture:
        Model architecture name.

        - vit_small:
            Resize -> ToTensor -> ImageNet Normalize

        - all other architectures / None:
            Resize -> ToTensor
    """

    transform_steps = [

        transforms.Resize(
            (
                IMG_SIZE,
                IMG_SIZE,
            )
        ),

        transforms.ToTensor(),

    ]

    if architecture == "vit_small":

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
# DataLoader
# ==========================================================

def get_dataloader(
    split="test",
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    architecture=None,
    batch_size=DEFAULT_BATCH_SIZE,
):
    """
    Build Food101 DataLoader.

    The architecture argument controls preprocessing.
    The default batch size is explicitly set to 256.
    """

    transform = build_transform(
        architecture=architecture,
    )

    dataset = Food101Dataset(
        split=split,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return loader
