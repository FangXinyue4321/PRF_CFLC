"""
Food101 Dataset Loader

负责:
    - 加载 Food101
    - 使用官方 train/test split
    - 构建 DataLoader
"""

import os

from PIL import Image

import torch

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from configs.dataset_config import DATASETS
from configs.path_config import DATASET_ROOT



# ==========================================================
# Dataset Config
# ==========================================================

DATASET_NAME = "food101"

IMG_SIZE = DATASETS[DATASET_NAME]["img_size"]

BATCH_SIZE = DATASETS[DATASET_NAME]["batch_size"]

DATA_DIR = os.path.join(
    DATASET_ROOT,
    DATASET_NAME
)



# ==========================================================
# Dataset
# ==========================================================

class Food101Dataset(Dataset):

    def __init__(
            self,
            split="test",
            transform=None):


        self.transform = transform


        # -----------------------------
        # image root
        # -----------------------------

        self.image_root = os.path.join(
            DATA_DIR,
            "images"
        )


        # -----------------------------
        # meta split file
        # -----------------------------

        if split == "train":

            split_file = os.path.join(
                DATA_DIR,
                "meta",
                "train.txt"
            )

        elif split == "test":

            split_file = os.path.join(
                DATA_DIR,
                "meta",
                "test.txt"
            )

        else:

            raise ValueError(
                f"Unsupported split: {split}"
            )


        # -----------------------------
        # load class mapping
        # -----------------------------

        classes_file = os.path.join(
            DATA_DIR,
            "meta",
            "classes.txt"
        )


        with open(classes_file, "r") as f:

            classes = [
                line.strip()
                for line in f.readlines()
            ]


        self.class_to_idx = {
            cls_name: idx
            for idx, cls_name in enumerate(classes)
        }


        # -----------------------------
        # load samples
        # -----------------------------

        self.samples = []


        with open(split_file, "r") as f:

            lines = [
                line.strip()
                for line in f.readlines()
            ]


        for line in lines:

            # example:
            # apple_pie/1005649

            class_name = line.split("/")[0]


            img_path = os.path.join(
                self.image_root,
                line + ".jpg"
            )


            label = self.class_to_idx[
                class_name
            ]


            self.samples.append(
                (
                    img_path,
                    label
                )
            )



    def __len__(self):

        return len(self.samples)



    def __getitem__(self, index):

        img_path, label = self.samples[index]


        image = Image.open(
            img_path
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


    dataset = Food101Dataset(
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