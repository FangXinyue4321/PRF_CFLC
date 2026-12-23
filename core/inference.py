"""
Inference Utilities

Responsibilities:
    - Perform forward inference.
    - Convert logits into probabilities.
    - Support vision, recurrent NLP, and Transformer NLP models.

Supported batch types
---------------------
1. Vision:
       (images, labels)

2. LSTM / GRU:
       (input_ids, lengths, labels)

3. BERT / ALBERT and other Hugging Face classifiers:
       Mapping-like batches, including:
       - dict
       - transformers.BatchEncoding

This module does NOT:
    - modify model parameters
    - perform perturbation
    - compute PRF or similarity metrics
"""

from collections.abc import Mapping

import torch
import torch.nn.functional as F


# ============================================================
# Logit extraction
# ============================================================

def _extract_logits(
    output,
):
    """
    Extract classification logits from common model outputs.

    Supports:
        - torch.Tensor
        - Hugging Face ModelOutput with .logits
        - Mapping containing "logits"
        - tuple/list whose first element is logits
    """

    if torch.is_tensor(
        output
    ):

        return output


    if hasattr(
        output,
        "logits",
    ):

        return output.logits


    if isinstance(
        output,
        Mapping,
    ):

        if "logits" not in output:

            raise KeyError(
                "Model output mapping does not "
                "contain 'logits'."
            )


        return output[
            "logits"
        ]


    if isinstance(
        output,
        (tuple, list),
    ):

        if len(
            output
        ) == 0:

            raise ValueError(
                "Model returned an empty "
                "tuple/list."
            )


        return output[
            0
        ]


    raise TypeError(
        "Unsupported model output type: "
        f"{type(output)}"
    )


# ============================================================
# Inference
# ============================================================

@torch.no_grad()
def inference(
    model,
    data_loader,
    device,
):
    """
    Run classification inference and return probabilities.

    Supported DataLoader batch formats
    ----------------------------------

    Vision:
        (images, labels)

    LSTM / GRU:
        (input_ids, lengths, labels)

    BERT / ALBERT:
        Mapping-like batch, for example:

        {
            "input_ids": ...,
            "attention_mask": ...,
            "token_type_ids": ...,
            "labels": ...
        }

    Hugging Face tokenizers commonly return BatchEncoding.
    BatchEncoding implements the Mapping interface and is
    therefore supported here.

    Returns
    -------
    numpy.ndarray
        Shape:
            (N, num_classes)
    """

    model.eval()


    outputs = []


    for batch in data_loader:

        # ====================================================
        # Transformer / mapping-style batches
        #
        # Covers:
        #   dict
        #   transformers.BatchEncoding
        #   other Mapping-compatible containers
        # ====================================================

        if isinstance(
            batch,
            Mapping,
        ):

            model_inputs = {}


            for key, value in batch.items():

                # Labels are not model inputs during inference.
                if key in {
                    "labels",
                    "label",
                }:

                    continue


                if torch.is_tensor(
                    value
                ):

                    value = value.to(
                        device,
                        non_blocking=True,
                    )


                model_inputs[
                    key
                ] = value


            if len(
                model_inputs
            ) == 0:

                raise ValueError(
                    "Mapping batch contains no "
                    "usable model inputs."
                )


            output = model(
                **model_inputs
            )


            logits = _extract_logits(
                output
            )


        # ====================================================
        # Tuple/list batches
        # ====================================================

        elif isinstance(
            batch,
            (tuple, list),
        ):

            # ------------------------------------------------
            # Vision:
            #     (images, labels)
            # ------------------------------------------------

            if len(
                batch
            ) == 2:

                images, _ = batch


                if not torch.is_tensor(
                    images
                ):

                    raise TypeError(
                        "For a two-element batch, "
                        "the first item is expected "
                        "to be an image tensor. "
                        f"Got: {type(images)}"
                    )


                images = images.to(
                    device,
                    non_blocking=True,
                )


                output = model(
                    images
                )


                logits = _extract_logits(
                    output
                )


            # ------------------------------------------------
            # LSTM / GRU:
            #     (input_ids, lengths, labels)
            # ------------------------------------------------

            elif len(
                batch
            ) == 3:

                (
                    input_ids,
                    lengths,
                    _,
                ) = batch


                if not torch.is_tensor(
                    input_ids
                ):

                    raise TypeError(
                        "RNN input_ids must be "
                        "a torch.Tensor. "
                        f"Got: {type(input_ids)}"
                    )


                if not torch.is_tensor(
                    lengths
                ):

                    raise TypeError(
                        "RNN lengths must be "
                        "a torch.Tensor. "
                        f"Got: {type(lengths)}"
                    )


                input_ids = input_ids.to(
                    device,
                    non_blocking=True,
                )


                lengths = lengths.to(
                    device,
                    non_blocking=True,
                )


                output = model(
                    input_ids,
                    lengths,
                )


                logits = _extract_logits(
                    output
                )


            else:

                raise ValueError(
                    "Unsupported tuple/list "
                    "batch length: "
                    f"{len(batch)}"
                )


        # ====================================================
        # Unsupported batch type
        # ====================================================

        else:

            raise TypeError(
                "Unsupported DataLoader batch type: "
                f"{type(batch)}"
            )


        # ====================================================
        # Validate logits
        # ====================================================

        if not torch.is_tensor(
            logits
        ):

            raise TypeError(
                "Extracted logits are not "
                "a torch.Tensor. "
                f"Got: {type(logits)}"
            )


        if logits.ndim != 2:

            raise ValueError(
                "Classification logits must "
                "have shape (N, C), got "
                f"{tuple(logits.shape)}"
            )


        # ====================================================
        # Convert logits to probabilities
        # ====================================================

        probs = F.softmax(
            logits,
            dim=1,
        )


        outputs.append(
            probs.detach().cpu()
        )


    # ========================================================
    # Concatenate all batches
    # ========================================================

    if len(
        outputs
    ) == 0:

        raise RuntimeError(
            "DataLoader produced no batches."
        )


    probs = torch.cat(
        outputs,
        dim=0,
    )


    return probs.numpy()
