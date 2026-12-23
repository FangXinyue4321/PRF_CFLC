import os
import gc
import numpy as np
import pandas as pd

import torch

from itertools import combinations

from scipy.stats import ttest_1samp


# =====================================================
# Project imports
# =====================================================

from models.loader import load_model

from datasets import load_dataset

from analysis.inference import inference


from perturbation.weight_perturbation import (
    apply_weight_ablation,
    restore_weight
)


from configs.perturbation_config import (
    ZERO_RATE,
    K,
    M,
    NUM_CROSS_SAMPLE_PAIRS
)


from configs.layer_config import LAYERS

from configs.rq1_config import EXPERIMENTS



# =====================================================
# Device
# =====================================================

DEVICE = "cuda"



# =====================================================
# Save path
# =====================================================

SAVE_DIR = (
    os.path.join(os.environ["PRF_RQ1_OUTPUT_ROOT"], 'table1')
)

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)


SAVE_PATH = os.path.join(
    SAVE_DIR,
    "rq1_table1.xlsx"
)





# =====================================================
# Cosine similarity
# =====================================================

def cosine_similarity_batch(
        A,
        B
):

    """
    A,B:
        (N,C)

    return:
        (N,)
    """

    dot = np.sum(
        A * B,
        axis=1
    )


    na = np.linalg.norm(
        A,
        axis=1
    )


    nb = np.linalg.norm(
        B,
        axis=1
    )


    return dot / (
        na * nb + 1e-12
    )






# =====================================================
# Compute PRF directions
# =====================================================

def compute_prf_directions(
        model,
        layer,
        loader
):


    print(
        "Processing layer:",
        layer
    )



    # ---------------------------------
    # original output
    # ---------------------------------

    original_probs = inference(
        model,
        loader,
        DEVICE
    )



    all_runs = []



    # M independent Monte Carlo runs

    for m in range(M):


        print(
            f"Run {m+1}/{M}"
        )


        deltas = []



        # K perturbations

        for k in range(K):


            backup = apply_weight_ablation(
                model,
                layer,
                ZERO_RATE
            )


            probs = inference(
                model,
                loader,
                DEVICE
            )


            restore_weight(
                model,
                layer,
                backup
            )


            delta = (
                probs -
                original_probs
            )


            deltas.append(
                delta
            )



        deltas = np.array(
            deltas
        )
        # shape:
        # (K,N,C)



        # -----------------------------
        # Important:
        # average delta first
        # normalize afterwards
        # -----------------------------

        direction = np.mean(
            deltas,
            axis=0
        )


        norm = np.linalg.norm(
            direction,
            axis=1,
            keepdims=True
        )


        direction = direction / (
            norm + 1e-12
        )



        all_runs.append(
            direction
        )



        del deltas

        gc.collect()



    return np.array(
        all_runs
    )






# =====================================================
# ILC
# =====================================================

def compute_ilc(
        all_dirs
):


    """
    Intra-location consistency

    Compare same sample
    across independent runs


    all_dirs:
        (M,N,C)

    """


    M_num = all_dirs.shape[0]


    values = []



    for a,b in combinations(
            range(M_num),
            2
    ):


        cos = cosine_similarity_batch(
            all_dirs[a],
            all_dirs[b]
        )


        values.extend(
            cos
        )



    return float(
        np.mean(values)
    )







# =====================================================
# ILS
# =====================================================

def compute_ils(
        all_dirs
):


    """
    Inter-location similarity

    Same run,
    different samples


    """


    M_num,N,C = all_dirs.shape


    values=[]



    for m in range(M_num):


        vec = all_dirs[m]



        idx1 = np.random.randint(
            0,
            N,
            NUM_CROSS_SAMPLE_PAIRS
        )


        idx2 = np.random.randint(
            0,
            N,
            NUM_CROSS_SAMPLE_PAIRS
        )



        mask = (
            idx1 == idx2
        )



        while np.any(mask):


            idx2[mask] = np.random.randint(
                0,
                N,
                np.sum(mask)
            )


            mask = (
                idx1 == idx2
            )



        cos = cosine_similarity_batch(
            vec[idx1],
            vec[idx2]
        )


        values.extend(
            cos
        )



    return float(
        np.mean(values)
    )
# =====================================================
# Layer statistics
# =====================================================

def compute_layer_statistics(
        model,
        architecture,
        layer,
        layer_position,
        loader
):


    # ---------------------------------
    # PRF
    # ---------------------------------

    all_dirs = compute_prf_directions(
        model,
        layer,
        loader
    )



    # ---------------------------------
    # ILC
    # ---------------------------------

    ilc = compute_ilc(
        all_dirs
    )



    # ---------------------------------
    # ILS
    # ---------------------------------

    ils = compute_ils(
        all_dirs
    )



    # ---------------------------------
    # significance test
    #
    # H0:
    #     ILC <= ILS
    #
    # H1:
    #     ILC > ILS
    #
    # ---------------------------------


    differences=[]


    M_num = all_dirs.shape[0]



    for a,b in combinations(
            range(M_num),
            2
    ):


        same_sample_cos = cosine_similarity_batch(
            all_dirs[a],
            all_dirs[b]
        )


        diff = (
            same_sample_cos -
            ils
        )


        differences.extend(
            diff
        )



    differences=np.array(
        differences
    )



    # one sample t-test
    # against zero

    test = ttest_1samp(
        differences,
        0
    )


    p_value = test.pvalue / 2



    # 如果均值方向相反
    # 单边p应该接近1

    if test.statistic < 0:

        p_value = 1 - p_value



    result = {


        "model":
            architecture,


        "layer":
            layer,


        "Layer position":
            layer_position,


        "ILC":
            ilc,


        "ILS":
            ils,


        "p":
            float(p_value)

    }



    return result







# =====================================================
# Incremental save
# =====================================================

def append_result_to_excel(
        result,
        save_path
):


    new_df = pd.DataFrame(
        [result]
    )



    if os.path.exists(
            save_path
    ):


        old_df = pd.read_excel(
            save_path
        )


        df = pd.concat(
            [
                old_df,
                new_df
            ],
            ignore_index=True
        )


    else:

        df = new_df



    df.to_excel(
        save_path,
        index=False
    )









# =====================================================
# Check existing result
# =====================================================

def already_finished(
        architecture,
        layer,
        save_path
):


    if not os.path.exists(
            save_path
    ):

        return False



    df = pd.read_excel(
        save_path
    )



    mask = (

        (df["model"] == architecture)

        &

        (df["layer"] == layer)

    )



    return mask.any()







# =====================================================
# Main
# =====================================================

def main():


    print(
        "\nStart RQ1 Table1 experiment"
    )



    for exp in EXPERIMENTS:



        dataset = exp["dataset"]

        architecture = exp["architecture"]

        checkpoint = exp["checkpoint"]



        print(
            "\n======================"
        )


        print(
            dataset,
            architecture
        )


        print(
            "======================"
        )




        # ---------------------------------
        # load model
        # ---------------------------------

        model = load_model(
            dataset,
            architecture,
            checkpoint,
            DEVICE
        )


        model.eval()




        # ---------------------------------
        # dataset
        # ---------------------------------

        loader = load_dataset(
            dataset
        )




        # ---------------------------------
        # layers from layer_config
        # ---------------------------------

        layer_dict = LAYERS[
            architecture
        ]



        for layer_key, layer_info in layer_dict.items():


            layer = layer_info[
                "parameter"
            ]


            layer_position = layer_info[
                "position"
            ]



            print(
                "\nLayer:",
                layer_position,
                layer
            )




            # skip existing

            if already_finished(
                    architecture,
                    layer,
                    SAVE_PATH
            ):


                print(
                    "Skip finished:",
                    layer
                )


                continue




            try:


                result = compute_layer_statistics(
                    model,
                    architecture,
                    layer,
                    layer_position,
                    loader
                )



                append_result_to_excel(
                    result,
                    SAVE_PATH
                )



                print(
                    "Saved:"
                )

                print(
                    result
                )



            except Exception as e:


                print(
                    "\nError:"
                )


                print(
                    architecture,
                    layer
                )


                print(
                    e
                )



            finally:


                gc.collect()

                torch.cuda.empty_cache()






        # ---------------------------------
        # release model
        # ---------------------------------

        del model


        gc.collect()

        torch.cuda.empty_cache()




    print(
        "\nAll experiments finished."
    )





if __name__ == "__main__":

    main()