"""
GRU model builder for AG News.

This architecture must exactly match the GRU training script:

- Embedding dim : 128
- Hidden dim    : 256
- GRU layers    : 2
- Dropout       : 0.3
- Num classes   : 4
- Padding index : 0

The vocabulary is shared with the LSTM model and stored under:

    MODEL_ROOT/agnews/text_assets/vocab.json
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from configs.dataset_config import DATASETS
from configs.path_config import MODEL_ROOT


# ==========================================================
# Shared AG News text assets
# ==========================================================

VOCAB_PATH = (
    Path(MODEL_ROOT)
    / "agnews"
    / "text_assets"
    / "vocab.json"
)


# ==========================================================
# GRU classifier
# ==========================================================

class GRUClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3,
        num_classes=4,
        pad_idx=0,
    ):

        super().__init__()


        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx,
        )


        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0.0
            ),
        )


        self.dropout = nn.Dropout(
            dropout
        )


        self.fc = nn.Linear(
            hidden_dim,
            num_classes,
        )


    def forward(
        self,
        input_ids,
        lengths,
    ):

        # --------------------------------------------------
        # Embedding
        # --------------------------------------------------

        embedded = self.embedding(
            input_ids
        )


        # --------------------------------------------------
        # Packed sequence
        # --------------------------------------------------

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )


        # --------------------------------------------------
        # GRU
        #
        # GRU returns:
        #     output, hidden
        #
        # hidden shape:
        #     (num_layers, batch, hidden_dim)
        # --------------------------------------------------

        _, hidden = self.gru(
            packed
        )


        # Final recurrent layer representation
        representation = hidden[-1]


        # --------------------------------------------------
        # Classification
        # --------------------------------------------------

        representation = self.dropout(
            representation
        )


        logits = self.fc(
            representation
        )


        return logits


# ==========================================================
# Builder helpers
# ==========================================================

def _load_vocab_size():

    if not VOCAB_PATH.exists():

        raise FileNotFoundError(
            "Shared AG News vocabulary not found: "
            f"{VOCAB_PATH}"
        )


    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        vocab = json.load(
            f
        )


    return len(
        vocab
    )


# ==========================================================
# Public builder interface
# ==========================================================

def build_model(
    dataset_name: str,
):

    if dataset_name != "agnews":

        raise ValueError(
            "GRU builder currently supports only "
            f"AG News. Got: {dataset_name}"
        )


    if dataset_name not in DATASETS:

        raise KeyError(
            f"Dataset not found in DATASETS config: "
            f"{dataset_name}"
        )


    vocab_size = _load_vocab_size()


    num_classes = DATASETS[
        dataset_name
    ][
        "num_classes"
    ]


    model = GRUClassifier(
        vocab_size=vocab_size,
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3,
        num_classes=num_classes,
        pad_idx=0,
    )


    return model
