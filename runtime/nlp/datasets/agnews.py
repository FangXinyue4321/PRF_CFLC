"""
AG News Dataset Loader for RQ experiments.

This file intentionally reproduces the tokenizer and vocabulary protocol
used by the final LSTM/GRU training scripts.

Shared assets:
    MODEL_ROOT/agnews/text_assets/vocab.json
    MODEL_ROOT/agnews/text_assets/tokenizer_config.json
"""

import json
import random
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from configs.path_config import DATASET_ROOT, MODEL_ROOT


DATA_DIR = Path(DATASET_ROOT) / "agnews"

TRAIN_FILE = DATA_DIR / "train.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"

TEXT_ASSET_ROOT = (
    Path(MODEL_ROOT)
    / "agnews"
    / "text_assets"
)

VOCAB_PATH = (
    TEXT_ASSET_ROOT
    / "vocab.json"
)

TOKENIZER_CONFIG_PATH = (
    TEXT_ASSET_ROOT
    / "tokenizer_config.json"
)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

MAX_LENGTH = 128
NUM_CLASSES = 4
SPLIT_SEED = 42
VAL_RATIO = 0.10


def tokenize(text):
    """
    Exact tokenizer used during LSTM/GRU training:
    lowercase + words + punctuation as separate tokens.
    """
    text = text.lower()

    return re.findall(
        r"\b\w+\b|[^\w\s]",
        text,
    )


def load_jsonl(path):
    samples = []

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            obj = json.loads(line)

            if "text" in obj:
                text = str(obj["text"])
            else:
                title = str(
                    obj.get("title", "")
                )
                description = str(
                    obj.get(
                        "description",
                        "",
                    )
                )
                text = (
                    title
                    + " "
                    + description
                ).strip()

            label = int(obj["label"])

            if 1 <= label <= 4:
                label -= 1

            if not 0 <= label < NUM_CLASSES:
                raise ValueError(
                    f"Invalid AG News label: {label}"
                )

            samples.append(
                {
                    "text": text,
                    "label": label,
                }
            )

    return samples


def split_train_val(
    samples,
    val_ratio=VAL_RATIO,
    split_seed=SPLIT_SEED,
):
    indices = list(
        range(len(samples))
    )

    rng = random.Random(
        split_seed
    )
    rng.shuffle(indices)

    num_val = int(
        len(indices)
        * val_ratio
    )

    val_indices = indices[:num_val]
    train_indices = indices[num_val:]

    return (
        [samples[i] for i in train_indices],
        [samples[i] for i in val_indices],
    )


def load_vocab(
    vocab_path=VOCAB_PATH,
):
    with open(
        vocab_path,
        "r",
        encoding="utf-8",
    ) as f:
        vocab = json.load(f)

    vocab = {
        str(token): int(index)
        for token, index
        in vocab.items()
    }

    if PAD_TOKEN not in vocab:
        raise ValueError(
            f"{PAD_TOKEN} missing from vocabulary."
        )

    if UNK_TOKEN not in vocab:
        raise ValueError(
            f"{UNK_TOKEN} missing from vocabulary."
        )

    return vocab


class AGNewsDataset(Dataset):

    def __init__(
        self,
        samples,
        vocab,
        max_length=MAX_LENGTH,
    ):
        self.samples = samples
        self.vocab = vocab
        self.max_length = max_length

        self.pad_idx = vocab[
            PAD_TOKEN
        ]
        self.unk_idx = vocab[
            UNK_TOKEN
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(
        self,
        idx,
    ):
        sample = self.samples[idx]

        tokens = tokenize(
            sample["text"]
        )

        ids = [
            self.vocab.get(
                token,
                self.unk_idx,
            )
            for token in tokens
        ]

        ids = ids[:self.max_length]

        if len(ids) == 0:
            ids = [self.unk_idx]

        length = len(ids)

        if length < self.max_length:
            ids += (
                [self.pad_idx]
                * (
                    self.max_length
                    - length
                )
            )

        return (
            torch.tensor(
                ids,
                dtype=torch.long,
            ),
            torch.tensor(
                length,
                dtype=torch.long,
            ),
            torch.tensor(
                sample["label"],
                dtype=torch.long,
            ),
        )


def get_dataloader(
    split="test",
    batch_size=128,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    max_length=MAX_LENGTH,
    data_dir=None,
    vocab_path=None,
):
    root = (
        Path(data_dir)
        if data_dir is not None
        else DATA_DIR
    )

    vocab = load_vocab(
        vocab_path
        if vocab_path is not None
        else VOCAB_PATH
    )

    if split == "test":
        samples = load_jsonl(
            root / "test.jsonl"
        )

    elif split in {
        "train",
        "validation",
        "val",
    }:
        original_train = load_jsonl(
            root / "train.jsonl"
        )

        train_samples, val_samples = (
            split_train_val(
                original_train
            )
        )

        samples = (
            train_samples
            if split == "train"
            else val_samples
        )

    else:
        raise ValueError(
            "AG News split must be one of: "
            "train, validation/val, test."
        )

    dataset = AGNewsDataset(
        samples=samples,
        vocab=vocab,
        max_length=max_length,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
