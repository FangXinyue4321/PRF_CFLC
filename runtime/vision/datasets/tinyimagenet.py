"""
TinyImageNet Dataset Loader

Responsibilities:
    - Load TinyImageNet train / val split
    - Keep the existing CNN preprocessing unchanged
    - Apply ImageNet normalization for ViT-Tiny
    - Build DataLoader with configurable batch size

Important:
    TinyImageNet ResNet50 models in this project were evaluated with:
        Resize -> ToTensor

    TinyImageNet ViT-Tiny models were trained/evaluated with:
        Resize -> ToTensor -> ImageNet Normalize
"""

import glob
import os

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from configs.dataset_config import DATASETS
from configs.path_config import DATASET_ROOT


# ==========================================================
# Dataset Config
# ==========================================================

DATASET_NAME = "tinyimagenet"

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
# Utils
# ==========================================================

def parse_annotation_line(line):
    """
    Parse one line in val_annotations.txt.

    Returns
    -------
    filename : str
    class_id : str
    """

    parts = line.strip().split("\t")

    return (
        parts[0],
        parts[1],
    )


# ==========================================================
# Dataset
# ==========================================================

class TinyImageNetDataset(Dataset):

    def __init__(
        self,
        split="val",
        transform=None,
    ):

        self.transform = transform
        self.split = split
        self.data_dir = DATA_DIR

        if split == "train":

            train_dir = os.path.join(
                self.data_dir,
                "train",
            )

            class_dirs = glob.glob(
                os.path.join(
                    train_dir,
                    "*",
                )
            )

            self.class_to_idx = {
                os.path.basename(folder): idx
                for idx, folder in enumerate(
                    sorted(class_dirs)
                )
            }

            self.samples = []

            for class_name, label in self.class_to_idx.items():

                image_dir = os.path.join(
                    train_dir,
                    class_name,
                    "images",
                )

                for img_file in glob.glob(
                    os.path.join(
                        image_dir,
                        "*.JPEG",
                    )
                ):

                    self.samples.append(
                        (
                            img_file,
                            label,
                        )
                    )

        elif split == "val":

            val_dir = os.path.join(
                self.data_dir,
                "val",
            )

            annotation_file = os.path.join(
                val_dir,
                "val_annotations.txt",
            )

            with open(
                annotation_file,
                "r",
            ) as f:

                annotations = f.readlines()

            wnids_file = os.path.join(
                self.data_dir,
                "wnids.txt",
            )

            with open(
                wnids_file,
                "r",
            ) as f:

                wnids = [
                    line.strip()
                    for line in f
                ]

            self.class_to_idx = {
                wnid: idx
                for idx, wnid in enumerate(
                    sorted(wnids)
                )
            }

            self.samples = []

            for line in annotations:

                filename, class_id = (
                    parse_annotation_line(
                        line
                    )
                )

                image_path = os.path.join(
                    val_dir,
                    "images",
                    filename,
                )

                label = self.class_to_idx[
                    class_id
                ]

                self.samples.append(
                    (
                        image_path,
                        label,
                    )
                )

        else:

            raise ValueError(
                f"Unsupported split: {split}"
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

        - vit_tiny:
            Resize -> ToTensor -> ImageNet Normalize

        - all other architectures / None:
            Resize -> ToTensor

    Notes
    -----
    This intentionally preserves the historical preprocessing
    used by TinyImageNet CNN models in this project.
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
# DataLoader
# ==========================================================

def get_dataloader(
    split="val",
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    architecture=None,
    batch_size=DEFAULT_BATCH_SIZE,
):
    """
    Build TinyImageNet DataLoader.

    The architecture argument controls preprocessing.
    The default batch size is explicitly set to 256.
    """

    transform = build_transform(
        architecture=architecture,
    )

    dataset = TinyImageNetDataset(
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
