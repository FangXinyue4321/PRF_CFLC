"""
Model Loader

Responsibilities
----------------
1. Build an empty model using the corresponding Builder.
2. Load checkpoint weights.
3. Switch the model to evaluation mode.
4. Return the ready-to-use model.

Supported checkpoint styles
---------------------------
Vision / RNN:
    ordinary PyTorch .pth checkpoint

BERT / ALBERT:
    Hugging Face save_pretrained() directory containing
    pytorch_model.bin
"""

from pathlib import Path

import torch

from configs.path_config import MODEL_ROOT


# ==========================================================
# Dynamic Builder Registry
# ==========================================================

BUILDER_REGISTRY = {

    "vit_tiny":
        "models.builders.vit_tiny",

    "resnet18":
        "models.builders.resnet18",

    "resnet34":
        "models.builders.resnet34",

    "resnet50":
        "models.builders.resnet50",

    "vgg11":
        "models.builders.vgg11",

    "vgg16":
        "models.builders.vgg16",

    "densenet40":
        "models.builders.densenet40",

    "densenet121":
        "models.builders.densenet121",

    "vgg19":
        "models.builders.vgg19",

    "vit_small":
        "models.builders.vit_small",

    # NLP
    "bert":
        "models.builders.bert",

    "albert":
        "models.builders.albert",

    "lstm":
        "models.builders.lstm",

    "gru":
        "models.builders.gru",
}


HF_ARCHITECTURES = {
    "bert",
    "albert",
}


# ==========================================================
# Builder
# ==========================================================

def get_builder(
    architecture: str,
):
    if architecture not in BUILDER_REGISTRY:
        raise ValueError(
            f"Unknown architecture: {architecture}"
        )

    module_name = (
        BUILDER_REGISTRY[
            architecture
        ]
    )

    module = __import__(
        module_name,
        fromlist=["build_model"],
    )

    return module.build_model


# ==========================================================
# State-dict helpers
# ==========================================================

def _extract_state_dict(
    checkpoint_obj,
):
    """
    Accept:
        raw state_dict
        {"state_dict": ...}
        {"model_state_dict": ...}
        {"model": ...}
    """

    if not isinstance(
        checkpoint_obj,
        dict,
    ):
        raise TypeError(
            "Checkpoint must be a dict."
        )

    for key in [
        "state_dict",
        "model_state_dict",
        "model",
    ]:
        if (
            key in checkpoint_obj
            and isinstance(
                checkpoint_obj[key],
                dict,
            )
        ):
            return (
                checkpoint_obj[key]
            )

    return checkpoint_obj


def _load_state_dict_file(
    checkpoint_path,
    device,
):
    obj = torch.load(
        checkpoint_path,
        map_location=device,
    )

    return _extract_state_dict(
        obj
    )


def _load_hf_directory(
    model,
    checkpoint_dir,
    device,
):
    checkpoint_dir = Path(
        checkpoint_dir
    )

    bin_path = (
        checkpoint_dir
        / "pytorch_model.bin"
    )

    safe_path = (
        checkpoint_dir
        / "model.safetensors"
    )

    if bin_path.exists():
        state_dict = (
            _load_state_dict_file(
                bin_path,
                device,
            )
        )

    elif safe_path.exists():
        try:
            from safetensors.torch import (
                load_file,
            )
        except ImportError as e:
            raise ImportError(
                "Checkpoint contains only "
                "model.safetensors, but "
                "safetensors is not installed."
            ) from e

        state_dict = load_file(
            str(safe_path),
            device=str(device),
        )

    else:
        raise FileNotFoundError(
            "No pytorch_model.bin or "
            "model.safetensors found in "
            f"{checkpoint_dir}"
        )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    return model


# ==========================================================
# Generic path loader
# ==========================================================

def load_model_from_path(
    dataset_name: str,
    architecture: str,
    checkpoint_path: str,
    device: str = "cuda",
):
    """
    Load a model from an arbitrary file or directory.

    File:
        standard PyTorch checkpoint

    Directory:
        Hugging Face save_pretrained() checkpoint
        (currently BERT / ALBERT)
    """

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{checkpoint_path}"
        )

    build_model = get_builder(
        architecture
    )

    model = build_model(
        dataset_name
    )

    if checkpoint_path.is_dir():

        if architecture not in (
            HF_ARCHITECTURES
        ):
            raise ValueError(
                "Directory checkpoints are "
                "currently supported only for "
                f"{sorted(HF_ARCHITECTURES)}. "
                f"Got: {architecture}"
            )

        model = _load_hf_directory(
            model,
            checkpoint_path,
            device,
        )

    else:
        state_dict = (
            _load_state_dict_file(
                checkpoint_path,
                device,
            )
        )

        model.load_state_dict(
            state_dict,
            strict=True,
        )

    model.to(
        device
    )

    model.eval()

    return model


# ==========================================================
# Conventional project-path loader
# ==========================================================

def load_model(
    dataset_name: str,
    architecture: str,
    checkpoint: str = "final",
    device: str = "cpu",
):
    """
    Preserve the original project interface.

    Existing visual models:
        MODEL_ROOT/dataset/architecture/checkpoint.pth

    For BERT / ALBERT, prefer load_model_from_path()
    because their fine-tuned checkpoints are directory-based.
    """

    checkpoint_path = (
        Path(MODEL_ROOT)
        / dataset_name
        / architecture
        / f"{checkpoint}.pth"
    )

    return load_model_from_path(
        dataset_name=dataset_name,
        architecture=architecture,
        checkpoint_path=str(
            checkpoint_path
        ),
        device=device,
    )
