"""
Weight Zero Ablation

Responsibilities
----------------
1. Apply random weight zero ablation to a target layer.
2. Restore the original weights after perturbation.

This module only modifies model parameters.
It does NOT perform inference or any experiment-specific computation.
"""

from typing import Dict

import numpy as np
import torch
import torch.nn as nn


# ==========================================================
# Apply Weight Zero Ablation
# ==========================================================

@torch.no_grad()
def apply_weight_ablation(
    model: nn.Module,
    layer_name: str,
    zero_rate: float,
) -> torch.Tensor:
    """
    Randomly set a proportion of weights in the specified layer to zero.

    Args
    ----
    model : nn.Module
        Target model.

    layer_name : str
        Name of the target layer.

    zero_rate : float
        Ratio of weights to set to zero.

    Returns
    -------
    torch.Tensor
        Backup of the original weight tensor.
    """

    # ------------------------------------------------------
    # Locate target parameter
    # ------------------------------------------------------

    target_param = None

    for name, param in model.named_parameters():
        if name == layer_name:
            target_param = param
            break

    if target_param is None:
        raise ValueError(f"Layer '{layer_name}' not found.")

    # ------------------------------------------------------
    # Backup original weights
    # ------------------------------------------------------

    backup = target_param.data.clone()

    # ------------------------------------------------------
    # Randomly zero selected weights
    # ------------------------------------------------------

    total = target_param.numel()
    num_zero = int(round(total * zero_rate))

    if num_zero == 0:
        return backup

    flat = target_param.data.view(-1)

    zero_indices = np.random.choice(
        total,
        num_zero,
        replace=False,
    )

    zero_indices = torch.from_numpy(zero_indices).to(flat.device)

    flat[zero_indices] = 0.0

    return backup


# ==========================================================
# Restore Original Weights
# ==========================================================

@torch.no_grad()
def restore_weight(
    model: nn.Module,
    layer_name: str,
    backup: torch.Tensor,
) -> None:
    """
    Restore the original weights of the specified layer.

    Args
    ----
    model : nn.Module
        Target model.

    layer_name : str
        Name of the target layer.

    backup : torch.Tensor
        Original weights returned by apply_weight_ablation().
    """

    for name, param in model.named_parameters():

        if name == layer_name:

            param.data.copy_(backup)

            return

    raise ValueError(f"Layer '{layer_name}' not found.")