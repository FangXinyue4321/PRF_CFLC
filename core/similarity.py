"""
Similarity Metrics for PRF Analysis

Responsibilities:
    - Compute cosine similarity
    - Compute ILC
    - Compute ILS

This module:
    - only operates on PRF vectors

This module does NOT:
    - load models
    - perform perturbation
    - compute PRF
"""
from pathlib import Path

import numpy as np
from itertools import combinations



# ==========================================================
# Basic cosine similarity
# ==========================================================


def cosine_similarity_batch(A, B):

    dot = np.sum(
        A * B,
        axis=1
    )


    norm_A = np.linalg.norm(
        A,
        axis=1
    )

    norm_B = np.linalg.norm(
        B,
        axis=1
    )


    cosine = (
        dot /
        (norm_A * norm_B + 1e-12)
    )


    return cosine




# ==========================================================
# ILC
# ==========================================================


def compute_ilc(
    all_prfs
):

    M = all_prfs.shape[0]


    similarities = []


    # all run pairs

    for a,b in combinations(
        range(M),
        2
    ):

        prf_a = all_prfs[a]

        prf_b = all_prfs[b]


        cos = cosine_similarity_batch(
            prf_a,
            prf_b
        )


        similarities.extend(
            cos
        )


    similarities = np.asarray(
        similarities
    )


    return {

        "mean":
            np.mean(similarities),

        "std":
            np.std(similarities),

        "values":
            similarities
    }





# ==========================================================
# ILS
# ==========================================================


def compute_ils(
    all_prfs,
    num_pairs
):


    M,N,C = all_prfs.shape


    all_values = []


    for m in range(M):

        prf = all_prfs[m]


        # random sample pairs

        idx_i = np.random.randint(
            0,
            N,
            size=num_pairs
        )

        idx_j = np.random.randint(
            0,
            N,
            size=num_pairs
        )


        # avoid identical samples

        mask = (
            idx_i == idx_j
        )


        while np.any(mask):

            idx_j[mask] = np.random.randint(
                0,
                N,
                size=np.sum(mask)
            )

            mask = (
                idx_i == idx_j
            )


        vec_i = prf[idx_i]

        vec_j = prf[idx_j]


        cos = cosine_similarity_batch(
            vec_i,
            vec_j
        )


        all_values.extend(
            cos
        )



    all_values = np.asarray(
        all_values
    )


    return {

        "mean":
            np.mean(all_values),

        "std":
            np.std(all_values),

        "values":
            all_values
    }

def compute_cross_strength_similarity(
    prf_dict
):


    strengths=list(
        prf_dict.keys()
    )


    matrix=np.zeros(
        (
            len(strengths),
            len(strengths)
        )
    )


    for i,s1 in enumerate(strengths):

        for j,s2 in enumerate(strengths):


            if i==j:

                matrix[i,j]=1.0
                continue



            #
            # use first PRF run
            #
            prf1=(
                prf_dict[s1][0]
            )

            prf2=(
                prf_dict[s2][0]
            )



            cosine = cosine_similarity_batch(
                prf1,
                prf2
            )


            matrix[i,j]=np.mean(
                cosine
            )


    return strengths,matrix

def compute_cflc(
    prf_a,
    prf_b
):
    """
    Compute CFLC between two saved PRFs.

    Args:
        prf_a: (N, C)
        prf_b: (N, C)

    Returns:
        mean CFLC
        std CFLC
        individual sample-wise similarities
    """

    similarities = cosine_similarity_batch(
        prf_a,
        prf_b
    )

    return {
        "mean": np.mean(similarities),
        "std": np.std(similarities),
        "values": similarities
    }

# ==========================================================
# Load PRF from cache
# ==========================================================

def load_prf(prf_path):
    """
    Load a cached PRF from an .npz file.

    Parameters
    ----------
    prf_path : str or pathlib.Path
        Path to the saved PRF .npz file.

    Returns
    -------
    np.ndarray
        PRF array stored under the key "prf".
    """

    prf_path = str(prf_path)

    data = np.load(
        prf_path,
        allow_pickle=False
    )

    try:

        if "prf" not in data:
            raise KeyError(
                f"'prf' not found in file: {prf_path}"
            )

        prf = data["prf"]

    finally:

        data.close()

    return prf