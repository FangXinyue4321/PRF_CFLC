"""
RQ1: Perturbation Strength Robustness Analysis


Purpose:

1. Evaluate PRF stability under different weight ablation strengths.

2. Compute:

    - ILC:
        Inter-run Local Consistency

    - ILS:
        Inter-location Similarity

    - Cross-strength CFLC:
        Consistency between PRFs obtained
        under different perturbation strengths.



This script only orchestrates experiments.

It does NOT:

    - define PRF estimation
    - define similarity metrics
    - define perturbation operations

"""


import os
import gc

import numpy as np
import pandas as pd

import torch

from openpyxl import load_workbook
# ==========================================================
# Project modules
# ==========================================================


from models.loader import load_model


from datasets import load_dataset


from analysis.prf import (
    estimate_prf
)


from analysis.similarity import (
    compute_ilc,
    compute_ils,
    compute_cross_strength_similarity,
    cosine_similarity_batch

)



from configs.rq1_config import (
    EXPERIMENTS,
    ZERO_RATES
)


from configs.perturbation_config import (
    K,
    M,
    NUM_CROSS_SAMPLE_PAIRS
)


from configs.layer_config import (
    LAYERS
)



# ==========================================================
# Device
# ==========================================================


DEVICE = "cuda"



# ==========================================================
# Save paths
# ==========================================================

SAVE_ROOT = (
    os.environ["PRF_RQ1_OUTPUT_ROOT"]
)


ILC_ILS_PATH = os.path.join(
    SAVE_ROOT,
    "strength_ilc_ils.xlsx"
)


SUMMARY_PATH = os.path.join(
    SAVE_ROOT,
    "strength_summary.xlsx"
)


CFLC_DIR = os.path.join(
    SAVE_ROOT,
    "cross_strength_cflc"
)



os.makedirs(
    SAVE_ROOT,
    exist_ok=True
)


os.makedirs(
    CFLC_DIR,
    exist_ok=True
)



# ==========================================================
# Excel incremental save
# ==========================================================
def append_excel(
        path,
        dataframe
):
    """
    Append dataframe to existing Excel file.

    Save after every layer to avoid losing
    long-running experiments.
    """

    # 如果文件不存在，直接创建
    if not os.path.exists(path):

        dataframe.to_excel(
            path,
            index=False
        )

        return


    # 已存在文件，追加写入

    book = load_workbook(path)

    sheet = book.active


    # 当前最后一行
    start_row = sheet.max_row + 1


    # 使用 pandas 写入临时内容
    for row in dataframe.itertuples(
        index=False,
        name=None
    ):

        sheet.append(row)


    book.save(path)

# ==========================================================
# Layer configuration parser
# ==========================================================


def get_selected_layers(
        architecture
):
    """
    Get selected layers from layer_config.py.


    Returns:

        list:

        [
            {
                "position":
                    "Early block",

                "parameter":
                    "xxx.weight"
            },

            ...
        ]

    """


    if architecture not in LAYERS:

        raise ValueError(
            f"No layer configuration for {architecture}"
        )


    layers=[]


    for key,value in LAYERS[architecture].items():

        layers.append(
            {
                "position":
                    value["position"],

                "parameter":
                    value["parameter"]
            }
        )


    return layers




# ==========================================================
# Analyze one layer under different strengths
# ==========================================================


def run_single_layer_strength_analysis(
        model,
        loader,
        model_name,
        layer_info
):

    """
    Analyze one layer.

    For each zero_rate:

        estimate M PRFs

        compute:

            ILC

            ILS



    Returns:


        ilc_ils_results:

            list of dict



        prf_by_strength:

            {
                zero_rate:
                    (M,N,C)
            }

    """


    layer_position = (
        layer_info["position"]
    )


    param_name = (
        layer_info["parameter"]
    )



    print(
        "\nLayer:",
        layer_position,
        param_name
    )



    ilc_ils_results=[]


    prf_by_strength={}



    # ==================================================
    # Loop perturbation strength
    # ==================================================


    for zero_rate in ZERO_RATES:


        print(
            f"\n  zero_rate={zero_rate}"
        )


        all_prfs=[]



        # ----------------------------------------------
        # Independent Monte Carlo runs
        # ----------------------------------------------


        for m in range(M):


            print(
                f"    PRF run {m+1}/{M}"
            )


            prf = estimate_prf(
                model=model,
                data_loader=loader,
                param_name=param_name,
                K=K,
                zero_rate=zero_rate,
                device=DEVICE
            )


            all_prfs.append(
                prf
            )



        all_prfs=np.stack(
            all_prfs,
            axis=0
        )



        # save for cross-strength analysis

        prf_by_strength[
            zero_rate
        ] = all_prfs



        # ==================================================
        # Similarity metrics
        # ==================================================


        ilc_result = compute_ilc(
            all_prfs
        )


        ils_result = compute_ils(
            all_prfs,
            NUM_CROSS_SAMPLE_PAIRS
        )



        ilc_ils_results.append(
            {

                "model":
                    model_name,


                "layer":
                    param_name,


                "layer_position":
                    layer_position,


                "zero_rate":
                    zero_rate,


                "ILC":
                    ilc_result["mean"],


                "ILS":
                    ils_result["mean"]

            }
        )



        # release

        gc.collect()



    return (
        ilc_ils_results,
        prf_by_strength
    )




# ==========================================================
# Save cross strength CFLC matrix
# ==========================================================

# ==========================================================
# Save cross strength CFLC matrix
# ==========================================================

def save_cross_strength_matrix(
        model_name,
        layer_key,
        zero_rates,
        strength_prfs
):

    """
    Save cross-strength CFLC matrix.

    One excel per model.
    One sheet per layer.

    Parameters
    ----------

    model_name:
        e.g. cifar10_resnet18


    layer_key:
        early
        middle
        late
        classifier


    zero_rates:
        list of perturbation strengths


    strength_prfs:

        {
            zero_rate:
                PRF direction

        }


        Each PRF:

            (N,C)


        NOTE:
            Only one Monte Carlo run
            is used for each strength.

    """


    matrix = np.zeros(
        (
            len(zero_rates),
            len(zero_rates)
        )
    )


    # ======================================================
    # Pairwise cross-strength similarity
    # ======================================================

    for i, rate_a in enumerate(zero_rates):

        for j, rate_b in enumerate(zero_rates):


            if i == j:

                matrix[i,j] = 1.0

                continue



            prf_a = strength_prfs[rate_a]

            prf_b = strength_prfs[rate_b]



            cosine = cosine_similarity_batch(
                prf_a,
                prf_b
            )


            matrix[i,j] = np.mean(
                cosine
            )



    # ======================================================
    # Save dataframe
    # ======================================================


    df = pd.DataFrame(

        matrix,

        index=[
            f"{r:.2f}"
            for r in zero_rates
        ],

        columns=[
            f"{r:.2f}"
            for r in zero_rates
        ]

    )



    file_path = os.path.join(
        CFLC_DIR,
        f"{model_name}.xlsx"
    )



    # ======================================================
    # Sheet name
    # ======================================================

    sheet_name = layer_key



    # ======================================================
    # Append sheet
    # ======================================================

    if os.path.exists(file_path):

        with pd.ExcelWriter(
            file_path,
            engine="openpyxl",
            mode="a",
            if_sheet_exists="replace"
        ) as writer:

            df.to_excel(
                writer,
                sheet_name=sheet_name
            )


    else:

        with pd.ExcelWriter(
            file_path,
            engine="openpyxl"
        ) as writer:

            df.to_excel(
                writer,
                sheet_name=sheet_name
            )

# ==========================================================
# Main Experiment
# ==========================================================

def main():

    print(
        "\n========== RQ1 Strength Analysis =========="
    )


    ilc_ils_records = []

    strength_records = []



    for exp in EXPERIMENTS:


        dataset = exp["dataset"]

        architecture = exp["architecture"]

        checkpoint = exp["checkpoint"]



        print(
            "\n===================================="
        )

        print(
            f"Model: {dataset} - {architecture}"
        )



        # --------------------------------------------------
        # Load model
        # --------------------------------------------------

        model = load_model(
            dataset,
            architecture,
            checkpoint,
            DEVICE
        )



        # --------------------------------------------------
        # Load dataset
        # --------------------------------------------------

        loader = load_dataset(
            dataset
        )



        # --------------------------------------------------
        # Get selected layers
        # --------------------------------------------------

        layers = LAYERS[architecture]


        selected_layers = []


        for key in [
            "early",
            "middle",
            "late",
            "classifier"
        ]:


            selected_layers.append(
                {

                    "key":
                        key,


                    "position":
                        layers[key]["position"],


                    "parameter":
                        layers[key]["parameter"]

                }
            )



        # ==================================================
        # Layer loop
        # ==================================================

        for layer_info in selected_layers:


            layer_key = layer_info["key"]

            layer_name = layer_info["parameter"]

            layer_position = layer_info["position"]



            print(
                "\n------------------------------------"
            )

            print(
                f"{layer_key}: {layer_position}"
            )

            print(
                layer_name
            )



            # ==================================================
            # Store PRFs
            # ==================================================

            strength_prfs_cflc = {}



            # ==================================================
            # Different perturbation strengths
            # ==================================================

            for zero_rate in ZERO_RATES:


                print(
                    f"\nZero rate = {zero_rate}"
                )


                run_prfs = []



                # ------------------------------------------
                # M independent PRF estimations
                # ------------------------------------------

                for m in range(M):


                    print(
                        f"Run {m+1}/{M}"
                    )


                    prf = estimate_prf(
                        model=model,
                        data_loader=loader,
                        param_name=layer_name,
                        K=K,
                        zero_rate=zero_rate,
                        device=DEVICE
                    )


                    run_prfs.append(
                        prf
                    )



                all_prfs = np.stack(
                    run_prfs,
                    axis=0
                )



                # ------------------------------------------
                # Save first run for CFLC
                # ------------------------------------------

                strength_prfs_cflc[
                    zero_rate
                ] = run_prfs[0]



                # ------------------------------------------
                # ILC
                # ------------------------------------------

                ilc = compute_ilc(
                    all_prfs
                )



                # ------------------------------------------
                # ILS
                # ------------------------------------------

                ils = compute_ils(
                    all_prfs,
                    NUM_CROSS_SAMPLE_PAIRS
                )



                record = {

                    "model":
                        f"{dataset}_{architecture}",


                    "layer":
                        layer_name,


                    "layer_position":
                        layer_position,


                    "zero_rate":
                        zero_rate,


                    "ILC":
                        ilc["mean"],


                    "ILS":
                        ils["mean"]

                }



                ilc_ils_records.append(
                    record
                )


                append_excel(
                    ILC_ILS_PATH,                     # 修正：ILC_ILS_SAVE_PATH → ILC_ILS_PATH
                    pd.DataFrame(
                        [record]
                    )
                )



                print(
                    "ILC:",
                    ilc["mean"],
                    "ILS:",
                    ils["mean"]
                )



                del all_prfs

                gc.collect()

                torch.cuda.empty_cache()



            # ==================================================
            # Cross-strength CFLC
            # ==================================================

            print(
                "\nComputing cross-strength similarity..."
            )


            rates = list(
                ZERO_RATES
            )


            pairwise_cflc = []



            for i in range(len(rates)):


                for j in range(
                    i+1,
                    len(rates)
                ):


                    rate_a = rates[i]

                    rate_b = rates[j]



                    prf_a = strength_prfs_cflc[
                        rate_a
                    ]


                    prf_b = strength_prfs_cflc[
                        rate_b
                    ]



                    #
                    # Each sample has one PRF direction.
                    #
                    # Compute sample-wise cosine first,
                    # then average over all samples.
                    #

                    cos = cosine_similarity_batch(
                        prf_a,
                        prf_b
                    )


                    cflc_value = np.mean(
                        cos
                    )


                    pairwise_cflc.append(
                        cflc_value
                    )



            pairwise_cflc = np.asarray(
                pairwise_cflc
            )



            summary = {


                "model":
                    f"{dataset}_{architecture}",


                "layer":
                    layer_name,


                "layer_position":
                    layer_position,


                "mean_CFLC":
                    np.mean(pairwise_cflc),


                "min_CFLC":
                    np.min(pairwise_cflc)

            }



            strength_records.append(
                summary
            )


            append_excel(
                SUMMARY_PATH,                        # 修正：STRENGTH_SAVE_PATH → SUMMARY_PATH
                pd.DataFrame(
                    [summary]
                )
            )



            # ==================================================
            # Save CFLC matrix
            # ==================================================

            save_cross_strength_matrix(
                model_name=f"{dataset}_{architecture}",

                layer_key=layer_key,

                zero_rates=ZERO_RATES,

                strength_prfs=strength_prfs_cflc
            )



            print(
                "Cross-strength mean:",
                np.mean(pairwise_cflc)
            )


            print(
                "Cross-strength minimum:",
                np.min(pairwise_cflc)
            )



        # ==================================================
        # Release model
        # ==================================================

        del model

        gc.collect()

        torch.cuda.empty_cache()



    print(
        "\n========== Finished =========="
    )


    print(
        "ILC/ILS saved:",
        ILC_ILS_PATH                         # 修正：ILC_ILS_SAVE_PATH → ILC_ILS_PATH
    )


    print(
        "Strength summary saved:",
        SUMMARY_PATH                         # 修正：STRENGTH_SAVE_PATH → SUMMARY_PATH
    )



if __name__ == "__main__":

    main()