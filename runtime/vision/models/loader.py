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
        "models.builders.vit_small"


}


# ==========================================================
# Load Builder Dynamically
# ==========================================================

def get_builder(architecture: str):
    """
    Dynamically import corresponding builder.

    Args:
        architecture:
            Model architecture name.

    Returns:
        build_model function
    """

    if architecture not in BUILDER_REGISTRY:
        raise ValueError(
            f"Unknown architecture: {architecture}"
        )

    module_name = BUILDER_REGISTRY[architecture]

    # import module only when needed
    module = __import__(
        module_name,
        fromlist=["build_model"]
    )

    return module.build_model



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
    dataset_name:
        Dataset name defined in dataset_config.py

    architecture:
        Model architecture name.

    checkpoint:
        Checkpoint name.

        Examples:
            initial
            final
            05
            10
            20

    device:
        cpu / cuda

    Returns
    -------
    torch.nn.Module
        Loaded evaluation model.
    """


    # ------------------------------------------------------
    # Get builder
    # ------------------------------------------------------

    build_model = get_builder(
        architecture
    )


    # ------------------------------------------------------
    # Build empty model
    # ------------------------------------------------------

    model = build_model(
        dataset_name
    )


    # ------------------------------------------------------
    # Locate checkpoint
    # ------------------------------------------------------

    checkpoint_path = (
        Path(MODEL_ROOT)
        / dataset_name
        / architecture
        / f"{checkpoint}.pth"
    )


    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )


    # ------------------------------------------------------
    # Load weights
    # ------------------------------------------------------

    state_dict = torch.load(
        checkpoint_path,
        map_location=device
    )


    model.load_state_dict(
        state_dict
    )


    # ------------------------------------------------------
    # Device
    # ------------------------------------------------------

    model.to(device)


    # ------------------------------------------------------
    # Evaluation mode
    # ------------------------------------------------------

    model.eval()


    return model

def load_model_from_path(
    dataset_name: str,
    architecture: str,
    checkpoint_path: str,
    device: str = "cuda",
):
    """
    Build a model using the registered builder and
    load weights from an arbitrary checkpoint path.
    """

    # --------------------------------------------------
    # 1. Get builder
    # --------------------------------------------------

    build_model = get_builder(architecture)

    # --------------------------------------------------
    # 2. Build empty model
    # --------------------------------------------------

    model = build_model(dataset_name)

    # --------------------------------------------------
    # 3. Load checkpoint
    # --------------------------------------------------

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(state_dict)

    # --------------------------------------------------
    # 4. Device
    # --------------------------------------------------

    model.to(device)

    # --------------------------------------------------
    # 5. Evaluation mode
    # --------------------------------------------------

    model.eval()

    return model