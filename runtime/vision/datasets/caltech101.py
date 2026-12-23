"""
Caltech101 Dataset Loader

负责：
    - 加载 Caltech101
    - 使用固定 train.txt / test.txt 划分
    - 构建 DataLoader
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

DATASET_NAME = "caltech101"

IMG_SIZE = DATASETS[DATASET_NAME]["img_size"]
BATCH_SIZE = DATASETS[DATASET_NAME]["batch_size"]

DATA_DIR = os.path.join(
    DATASET_ROOT,
    DATASET_NAME
)


# ==========================================================
# Dataset
# ==========================================================

class Caltech101Dataset(Dataset):

    def __init__(self,
                 split="test",
                 transform=None):

        self.transform = transform

        # --------------------------------------------------
        # 读取 train.txt 或 test.txt
        # --------------------------------------------------

        if split == "train":

            split_file = os.path.join(
                DATA_DIR,
                "train.txt"
            )

        elif split == "test":

            split_file = os.path.join(
                DATA_DIR,
                "test.txt"
            )

        else:

            raise ValueError(
                f"Unsupported split: {split}"
            )

        # --------------------------------------------------
        # 构建类别映射
        # --------------------------------------------------

        category_root = os.path.join(
            DATA_DIR,
            "101_ObjectCategories"
        )

        IGNORE_CLASSES = {
            "BACKGROUND_Google"
        }

        categories = sorted([
            d for d in os.listdir(category_root)
            if os.path.isdir(
                os.path.join(category_root, d)
            )
               and d not in IGNORE_CLASSES
        ])

        self.class_to_idx = {
            category: idx
            for idx, category in enumerate(categories)
        }

        # --------------------------------------------------
        # 加载样本
        # --------------------------------------------------

        self.samples = []

        with open(split_file, "r") as f:

            lines = [
                line.strip()
                for line in f.readlines()
            ]

        for relative_path in lines:

            image_path = os.path.join(
                DATA_DIR,
                relative_path
            )

            # 解析类别
            #
            # 101_ObjectCategories/Faces/image_0001.jpg
            #
            # ↓
            #
            # Faces

            category = relative_path.split(os.sep)[1]

            label = self.class_to_idx[
                category
            ]

            self.samples.append(
                (
                    image_path,
                    label
                )
            )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:

            image = self.transform(image)

        return image, label


# ==========================================================
# Transform
# ==========================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMG_SIZE, IMG_SIZE)
    ),

    transforms.ToTensor()

])

test_transform = transforms.Compose([

    transforms.Resize(
        (IMG_SIZE, IMG_SIZE)
    ),

    transforms.ToTensor()

])


# ==========================================================
# DataLoader
# ==========================================================

def get_dataloader(
        split="test",
        shuffle=False,
        num_workers=4,
        pin_memory=True):

    transform = (
        train_transform
        if split == "train"
        else test_transform
    )

    dataset = Caltech101Dataset(
        split=split,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return loader