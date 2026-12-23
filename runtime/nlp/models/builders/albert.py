"""
ALBERT-base-v2 Builder

Responsibilities
----------------
- Create an untrained AlbertForSequenceClassification.
- Do NOT load checkpoint weights.

The configuration matches standard ALBERT-base-v2.
"""

from transformers import (
    AlbertConfig,
    AlbertForSequenceClassification,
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

    config = AlbertConfig(
        vocab_size=30000,
        embedding_size=128,
        hidden_size=768,
        num_hidden_layers=12,
        num_hidden_groups=1,
        num_attention_heads=12,
        intermediate_size=3072,
        inner_group_num=1,
        hidden_act="gelu_new",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        num_labels=num_classes,
    )

    return (
        AlbertForSequenceClassification(
            config
        )
    )
