"""
BERT-base Builder

Responsibilities
----------------
- Create an untrained BertForSequenceClassification.
- Do NOT load checkpoint weights.

The configuration matches standard BERT-base-uncased.
"""

from transformers import (
    BertConfig,
    BertForSequenceClassification,
)

from configs.dataset_config import DATASETS


def build_model(
    dataset_name: str,
):
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    num_classes = (
        DATASETS[dataset_name][
            "num_classes"
        ]
    )

    config = BertConfig(
        vocab_size=30522,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        num_labels=num_classes,
    )

    return (
        BertForSequenceClassification(
            config
        )
    )
