"""
LSTM Builder for AG News.

Architecture is copied from the final training script.
Builder responsibilities:
- construct the exact trained architecture
- do not load checkpoint weights
"""

import json
from pathlib import Path

import torch.nn as nn

from configs.path_config import MODEL_ROOT


DEFAULT_VOCAB_PATH = (
    Path(MODEL_ROOT)
    / "agnews"
    / "text_assets"
    / "vocab.json"
)


class LSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_classes=4,
        pad_idx=0,
        dropout=0.3,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx,
        )

        self.lstm = nn.LSTM(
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
        embedded = self.embedding(
            input_ids
        )

        packed = (
            nn.utils.rnn
            .pack_padded_sequence(
                embedded,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
        )

        _, (hidden, _) = self.lstm(
            packed
        )

        representation = hidden[-1]

        representation = self.dropout(
            representation
        )

        return self.fc(
            representation
        )


def _load_vocab_info(
    vocab_path=DEFAULT_VOCAB_PATH,
):
    vocab_path = Path(vocab_path)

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

    return (
        max(vocab.values()) + 1,
        vocab["<PAD>"],
    )


def build_model(
    dataset_name: str,
):
    if dataset_name != "agnews":
        raise ValueError(
            "LSTM builder currently supports "
            f"AG News only, got: {dataset_name}"
        )

    vocab_size, pad_idx = (
        _load_vocab_info()
    )

    return LSTMClassifier(
        vocab_size=vocab_size,
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        num_classes=4,
        pad_idx=pad_idx,
        dropout=0.3,
    )
