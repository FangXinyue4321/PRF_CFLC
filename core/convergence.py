"""
Convergence analysis utilities for RQ1.

Responsibilities:
    - Compute Monte Carlo convergence curve
    - Generate random direction baseline

Input:
    perturbation responses

Output:
    cosine convergence values
"""


import numpy as np



# ==========================================================
# Normalize vectors
# ==========================================================

def normalize_vectors(vectors):
    """
    Normalize last dimension.

    Args:
        vectors:
            (..., C)

    Returns:
            same shape
    """

    norm = np.linalg.norm(
        vectors,
        axis=-1,
        keepdims=True
    )

    return vectors / (norm + 1e-12)



# ==========================================================
# Cosine similarity
# ==========================================================

def cosine_similarity(A, B):
    """
    Row-wise cosine similarity.

    A:
        (N,C)

    B:
        (N,C)

    return:
        (N,)
    """

    dot = np.sum(
        A * B,
        axis=1
    )

    norm_a = np.linalg.norm(
        A,
        axis=1
    )

    norm_b = np.linalg.norm(
        B,
        axis=1
    )


    return dot / (
        norm_a * norm_b + 1e-12
    )



# ==========================================================
# PRF convergence curve
# ==========================================================

def compute_convergence_curve(
        responses,
        sample_points
):
    """
    Compute Monte Carlo convergence curve.


    Args:

        responses:

            perturbation responses

            shape:

                (N,K,C)


            N:
                number of samples


            K:
                total perturbation number


            C:
                output dimension


        sample_points:

            list of perturbation numbers

            example:

                [1,2,5,10,15,20,25]


    Procedure:

        1.
        Compute final direction using K perturbations


        2.
        Compute directions using first n perturbations


        3.
        Compare with final direction


    Returns:

        dict

            key:
                perturbation number


            value:
                mean cosine similarity


    """


    N,K,C = responses.shape


    # final PRF direction

    final_response = np.mean(
        responses,
        axis=1
    )

    final_direction = normalize_vectors(
        final_response
    )


    results = {}


    for n in sample_points:


        partial_response = np.mean(
            responses[:, :n, :],
            axis=1
        )


        partial_direction = normalize_vectors(
            partial_response
        )


        cosine = cosine_similarity(
            partial_direction,
            final_direction
        )


        results[n] = {
            "mean":
                np.mean(cosine),

            "std":
                np.std(cosine),

            "values":
                cosine
        }


    return results




# ==========================================================
# Random vector baseline
# ==========================================================


def generate_random_responses(
        num_samples,
        num_trials,
        dim
):
    """
    Generate random unit vectors.

    Args:

        num_samples:
            N


        num_trials:
            K


        dim:
            output dimension C


    Returns:

        shape:

            (N,K,C)

    """


    random_vectors = np.random.randn(
        num_samples,
        num_trials,
        dim
    )


    random_vectors = normalize_vectors(
        random_vectors
    )


    return random_vectors