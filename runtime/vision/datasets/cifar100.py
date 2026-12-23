"""
CIFAR-100 Dataset Loader

负责：
    - 加载 CIFAR-100
    - 构建 DataLoader

不负责：
    - 模型训练
    - PRF计算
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

DATASET_NAME = "cifar100"

IMG_SIZE = DATASETS[DATASET_NAME]["img_size"]
BATCH_SIZE = DATASETS[DATASET_NAME]["batch_size"]

DATA_DIR = os.path.join(DATASET_ROOT, DATASET_NAME)


# ==========================================================
# Utils
# ==========================================================

def unpickle(file):
    with open(file, "rb") as f:
        return pickle.load(f, encoding="latin1")


# ==========================================================
# Dataset
# ==========================================================

class CIFAR100Dataset(Dataset):

    def __init__(self, split="test"):

        if split == "test":
            batch = unpickle(
                os.path.join(DATA_DIR, "test")
            )
        elif split == "train":
            batch = unpickle(
                os.path.join(DATA_DIR, "train")
            )
        else:
            raise ValueError(f"Unsupported split: {split}")

        self.images = batch["data"]

        self.labels = np.array(
            batch["fine_labels"]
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

    dataset = CIFAR100Dataset(split)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return loader