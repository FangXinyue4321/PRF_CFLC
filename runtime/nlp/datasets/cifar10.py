"""
CIFAR-10 Dataset Loader

负责：
    - 加载 CIFAR-10
    - 构建 DataLoader
"""

import os
import pickle

import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from configs.dataset_config import DATASETS
from configs.path_config import DATASET_ROOT


# ==========================================================
# Dataset Config
# ==========================================================

DATASET_NAME = "cifar10"

IMG_SIZE = DATASETS[DATASET_NAME]["img_size"]
BATCH_SIZE = DATASETS[DATASET_NAME]["batch_size"]

DATA_DIR = os.path.join(DATASET_ROOT, DATASET_NAME)


# ==========================================================
# Utils
# ==========================================================

def unpickle(file):

    with open(file, "rb") as fo:

        data = pickle.load(fo, encoding="bytes")

    return data


# ==========================================================
# Dataset
# ==========================================================

class CIFAR10Dataset(Dataset):

    def __init__(self, split="test"):

        if split != "test":
            raise NotImplementedError(
                "Current project only uses CIFAR10 test set."
            )

        batch = unpickle(
            os.path.join(DATA_DIR, "test_batch")
        )

        self.images = batch[b"data"]

        self.labels = np.array(
            batch[b"labels"]
        )

        self.images = self.images.reshape(
            -1,
            3,
            32,
            32
        ).astype(np.float32)

        self.images /= 255.0

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image = torch.from_numpy(
            self.images[index]
        )

        label = int(
            self.labels[index]
        )

        return image, label


# ==========================================================
# DataLoader
# ==========================================================

def get_dataloader(
        split="test",
        shuffle=False,
        num_workers=4,
        pin_memory=True):

    dataset = CIFAR10Dataset(split)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return loader