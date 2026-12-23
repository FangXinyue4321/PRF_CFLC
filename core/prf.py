"""
PRF Estimation Module

Responsibilities:
    - Estimate perturbation response field (PRF)
    - Perform Monte Carlo weight ablation
    - Aggregate perturbation responses

This module:
    - calls inference utilities
    - calls weight perturbation utilities

This module does NOT:
    - calculate ILC / ILS
    - select layers
    - load models
"""


import numpy as np
import torch

from .inference import inference
from .weight_perturbation import (
    apply_weight_ablation,
    restore_weight
)


# ==========================================================
# PRF computation
# ==========================================================

def compute_prf_direction(
    original_probs,
    perturbed_probs_list
):
    """
    Compute PRF direction from multiple perturbation responses.

    Args:
        original_probs:
            Original model probabilities.

            Shape:
                (N,C)


        perturbed_probs_list:
            List of perturbed probabilities.

            Length:
                K

            Each element:
                (N,C)


    Returns:
        numpy.ndarray:

            PRF directions.

            Shape:
                (N,C)

    """

    response_sum = np.zeros_like(
        original_probs,
        dtype=np.float32
    )


    for probs in perturbed_probs_list:

        response_sum += (
            probs - original_probs
        )


    # Monte Carlo expectation

    response_mean = (
        response_sum /
        len(perturbed_probs_list)
    )


    # sample-wise L2 normalization

    norms = np.linalg.norm(
        response_mean,
        axis=1,
        keepdims=True
    )


    valid = (
        norms.squeeze() > 1e-12
    )


    response_mean[valid] /= norms[valid]


    return response_mean



# ==========================================================
# Main PRF estimator
# ==========================================================

def estimate_prf(
    model,
    data_loader,
    param_name,
    K,
    zero_rate,
    device
):
    """
    Estimate PRF of a specific model parameter.

    Args:

        model:
            Loaded PyTorch model.


        data_loader:
            Dataset loader.

            Usually full test set.


        param_name:
            Parameter name to perturb.

            Obtained from layer_utils.py.


        K:
            Number of Monte Carlo perturbations.


        zero_rate:
            Weight ablation ratio.


        device:
            inference device.



    Returns:

        numpy.ndarray:

            PRF directions.

            Shape:
                (N,C)

    """


    print(
        f"Estimating PRF for {param_name}"
    )


    # --------------------------------------------------
    # 1. Original prediction
    # --------------------------------------------------

    original_probs = inference(
        model,
        data_loader,
        device
    )


    # --------------------------------------------------
    # 2. Monte Carlo perturbations
    # --------------------------------------------------

    perturbed_probs = []


    for k in range(K):

        print(
            f"Perturbation {k+1}/{K}"
        )


        # modify weights temporarily
        backup = apply_weight_ablation(
            model,
            param_name,
            zero_rate
        )


        # Restore the parameter even if inference raises.
        try:
            probs = inference(model, data_loader, device)
            perturbed_probs.append(probs)
        finally:
            restore_weight(model, param_name, backup)


    # --------------------------------------------------
    # 3. Compute PRF
    # --------------------------------------------------

    prf = compute_prf_direction(
        original_probs,
        perturbed_probs
    )


    return prf