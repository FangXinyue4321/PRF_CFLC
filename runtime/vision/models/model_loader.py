"""
Model Loader

Responsibilities
----------------
1. Build an empty model using the corresponding Builder.
2. Load checkpoint weights.
3. Switch the model to evaluation mode.
4. Return the ready-to-use model.
"""

from pathlib import Path

import torch

from configs.path_config import MODEL_ROOT

# import builders
from models.builders import (
    vit_tiny,
    resnet18,
    resnet34,
    resnet50,
    vgg11,
    vgg16,
    densenet40,
)

# ==========================================================
# Builder Registry
# ==========================================================

BUILDER_REGISTRY = {
    "vit_tiny": vit_tiny.build_model,
    "resnet18": resnet18.build_model,
    "resnet34": resnet34.build_model,
    "resnet50": resnet50.build_model,
    "vgg11": vgg11.build_model,
    "vgg16": vgg16.build_model,
    "densenet40": densenet40.build_model,
}


# ==========================================================
# Load Model
# ==========================================================

def load_model(
    dataset_name: str,
    architecture: str,
    checkpoint: str = "final",
    device: str = "cpu",
):
    """
    Load a trained model.

    Args
    ----
    dataset_name : str
        Dataset name.

    architecture : str
        Model architecture.

    checkpoint : str
        "initial", "final", "05", "10", ...

    device : str
        cpu / cuda

    Returns
    -------
    torch.nn.Module
    """

    if architecture not in BUILDER_REGISTRY:
        raise ValueError(f"Unknown architecture: {architecture}")

    # ------------------------------------------------------
    # Build empty model
    # ------------------------------------------------------

    model = BUILDER_REGISTRY[architecture](dataset_name)

    # ------------------------------------------------------
    # Checkpoint path
    # ------------------------------------------------------

    checkpoint_path = (
        Path(MODEL_ROOT)
        / dataset_name
        / architecture
        / f"{checkpoint}.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    # ------------------------------------------------------
    # Load weights
    # ------------------------------------------------------

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(state_dict)

    # ------------------------------------------------------
    # Device
    # ------------------------------------------------------

    model.to(device)

    # ------------------------------------------------------
    # Evaluation mode
    # ------------------------------------------------------

    model.eval()

    return model

"""
调用提示
epochs = [

    "05",

    "10",

    "20",

    "30",

    "40",

    "final"

]
for ckpt in epochs:

    model = load_model(

        dataset_name="tinyimagenet",

        architecture="vit_tiny",

        checkpoint=ckpt,

        device=device

    )

    ...
"""