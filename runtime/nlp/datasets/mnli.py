"""
MNLI Dataset Loader

Responsibilities
----------------
1. Read local MNLI parquet files.
2. Build a PyTorch Dataset.
3. Tokenize sentence pairs with the tokenizer belonging to the target model.
4. Build DataLoader for evaluation / PRF experiments.

Important
---------
BERT and ALBERT intentionally use their own pretrained tokenizers.
This loader therefore accepts either a tokenizer object or tokenizer_path.
"""

from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, DataLoader

from configs.dataset_config import DATASETS
from configs.path_config import DATASET_ROOT


DATASET_NAME = "mnli"

BATCH_SIZE = DATASETS[DATASET_NAME]["eval_batch_size"]
MAX_LENGTH = DATASETS[DATASET_NAME]["max_length"]

DATA_DIR = Path(DATASET_ROOT) / DATASET_NAME

SPLIT_FILES = {
    "train":
        "train-00000-of-00001.parquet",

    "validation_matched":
        "validation_matched-00000-of-00001.parquet",

    "validation_mismatched":
        "validation_mismatched-00000-of-00001.parquet",
}


class MNLIDataset(Dataset):

    def __init__(
        self,
        split="validation_matched",
        data_dir=None,
    ):
        if split not in SPLIT_FILES:
            raise ValueError(
                f"Unknown MNLI split: {split}. "
                f"Expected one of {list(SPLIT_FILES.keys())}"
            )

        root = (
            Path(data_dir)
            if data_dir is not None
            else DATA_DIR
        )

        file_path = (
            root / SPLIT_FILES[split]
        )

        if not file_path.exists():
            raise FileNotFoundError(
                f"MNLI parquet not found: {file_path}"
            )

        table = pq.read_table(
            file_path,
            columns=[
                "premise",
                "hypothesis",
                "label",
            ],
        )

        data = table.to_pydict()

        self.premises = data["premise"]
        self.hypotheses = data["hypothesis"]
        self.labels = [
            int(x)
            for x in data["label"]
        ]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "premise":
                self.premises[index],

            "hypothesis":
                self.hypotheses[index],

            "label":
                self.labels[index],
        }


class MNLITokenizerCollator:

    def __init__(
        self,
        tokenizer,
        max_length=MAX_LENGTH,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(
        self,
        batch,
    ):
        premises = [
            item["premise"]
            for item in batch
        ]

        hypotheses = [
            item["hypothesis"]
            for item in batch
        ]

        labels = torch.tensor(
            [
                item["label"]
                for item in batch
            ],
            dtype=torch.long,
        )

        encoded = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        encoded["labels"] = labels

        return encoded


def get_dataloader(
    split="validation_matched",
    tokenizer=None,
    tokenizer_path=None,
    batch_size=None,
    max_length=None,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    data_dir=None,
):
    """
    Build MNLI DataLoader.

    One of tokenizer / tokenizer_path must be provided.

    Examples
    --------
    BERT:
        get_dataloader(
            tokenizer_path="<input-root>/saved_models/mnli/bert_base_uncased/.../final_model"
        )

    ALBERT:
        get_dataloader(
            tokenizer_path="<input-root>/saved_models/mnli/albert_base_v2/.../final_model"
        )
    """

    if tokenizer is None:
        if tokenizer_path is None:
            raise ValueError(
                "MNLI loader requires tokenizer "
                "or tokenizer_path."
            )

        from transformers import AutoTokenizer

        tokenizer = (
            AutoTokenizer
            .from_pretrained(
                tokenizer_path,
                local_files_only=True,
                use_fast=True,
            )
        )

    if batch_size is None:
        batch_size = BATCH_SIZE

    if max_length is None:
        max_length = MAX_LENGTH

    dataset = MNLIDataset(
        split=split,
        data_dir=data_dir,
    )

    collator = MNLITokenizerCollator(
        tokenizer=tokenizer,
        max_length=max_length,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )
