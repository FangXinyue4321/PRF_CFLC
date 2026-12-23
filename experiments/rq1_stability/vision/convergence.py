import os
import gc
import numpy as np
import pandas as pd

import torch
from itertools import combinations


# ================================
# Project imports
# ================================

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
    M
)


# ================================
# Experiment Config
# ================================


EXPERIMENTS = [

    {
        "dataset": "caltech101",
        "architecture": "vgg19",
        "checkpoint": "final",

        "layers":[

            "features.3.weight",
            "features.23.weight",
            "features.43.weight",
            "fc.weight"

        ]
    },


    {
        "dataset": "food101",
        "architecture": "vit_small",
        "checkpoint": "final",

        "layers":[

            "blocks.3.attn.qkv.weight",
            "blocks.5.attn.qkv.weight",
            "blocks.8.attn.qkv.weight",
            "head.weight"

        ]
    },


    {
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",
        "checkpoint": "final",

        "layers":[

            "blocks.3.attn.qkv.weight",
            "blocks.5.attn.qkv.weight",
            "blocks.8.attn.qkv.weight",
            "head.weight"

        ]
    }

]


PERTURBATION_POINTS = [
    1,
    2,
    5,
    10,
    15,
    20,
    25
]


DEVICE="cuda"


SAVE_DIR = (
    os.path.join(os.environ["PRF_RQ1_OUTPUT_ROOT"], 'fig1')
)

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)



# ================================
# Cosine
# ================================

def cosine_similarity_batch(A,B):

    dot=np.sum(A*B,axis=1)

    na=np.linalg.norm(A,axis=1)
    nb=np.linalg.norm(B,axis=1)

    return dot/(na*nb+1e-12)



# ================================
# Random baseline
# ================================


def compute_random_curve(
        num_samples,
        dim,
        points
):

    """
    Generate random unit vectors
    and compute convergence.
    """


    vectors=np.random.randn(
        num_samples,
        max(points),
        dim
    )


    norms=np.linalg.norm(
        vectors,
        axis=2,
        keepdims=True
    )

    vectors/=norms



    final=np.mean(
        vectors,
        axis=1
    )


    final/=(
        np.linalg.norm(
            final,
            axis=1,
            keepdims=True
        )
        +1e-12
    )



    results=[]


    for n in points:


        partial=np.mean(
            vectors[:,:n],
            axis=1
        )


        partial/=(
            np.linalg.norm(
                partial,
                axis=1,
                keepdims=True
            )
            +1e-12
        )


        cos=cosine_similarity_batch(
            partial,
            final
        )


        results.append(
            {
                "type":"Random",
                "perturbation_number":n,
                "mean_cosine":float(np.mean(cos)),
                "std":float(np.std(cos))
            }
        )


    return results




# ================================
# PRF convergence
# ================================


def compute_prf_curve(
        model,
        layer,
        loader,
        points
):


    print(
        "Processing:",
        layer
    )


    original_probs=inference(
        model,
        loader,
        DEVICE
    )



    all_dirs=[]


    for m in range(M):

        print(
            f"Run {m+1}/{M}"
        )

        dirs=[]


        for k in range(max(points)):


            backup=apply_weight_ablation(
                model,
                layer,
                ZERO_RATE
            )


            probs=inference(
                model,
                loader,
                DEVICE
            )


            restore_weight(
                model,
                layer,
                backup
            )


            dirs.append(
                probs-original_probs
            )



        dirs=np.array(dirs)


        final=np.mean(
            dirs,
            axis=0
        )


        final/=(
            np.linalg.norm(
                final,
                axis=1,
                keepdims=True
            )
            +1e-12
        )


        all_dirs.append(
            dirs
        )



    all_dirs=np.array(all_dirs)



    results=[]


    # M次实验平均

    for n in points:


        cos_values=[]


        for m in range(M):


            partial=np.mean(
                all_dirs[m,:n],
                axis=0
            )


            partial/=(
                np.linalg.norm(
                    partial,
                    axis=1,
                    keepdims=True
                )
                +1e-12
            )


            final=np.mean(
                all_dirs[m],
                axis=0
            )


            final/=(
                np.linalg.norm(
                    final,
                    axis=1,
                    keepdims=True
                )
                +1e-12
            )


            cos=cosine_similarity_batch(
                partial,
                final
            )


            cos_values.extend(
                cos
            )



        results.append(
            {
                "layer":layer,
                "type":"PRF",
                "perturbation_number":n,
                "mean_cosine":
                    np.mean(cos_values),
                "std":
                    np.std(cos_values)
            }
        )


    return results




# ================================
# Main
# ================================


def main():


    for exp in EXPERIMENTS:


        dataset=exp["dataset"]

        arch=exp["architecture"]

        ckpt=exp["checkpoint"]



        print(
            "\n=========="
        )

        print(
            dataset,
            arch
        )



        model=load_model(
            dataset,
            arch,
            ckpt,
            DEVICE
        )



        loader=load_dataset(
            dataset
        )



        # -------------------------
        # random once
        # -------------------------

        sample_batch=next(iter(loader))[0]

        with torch.no_grad():

            out=model(
                sample_batch.to(DEVICE)
            )


        num_samples=len(loader.dataset)

        dim=out.shape[1]



        random_results=compute_random_curve(
            num_samples,
            dim,
            PERTURBATION_POINTS
        )



        all_results=[]


        for layer in exp["layers"]:


            results=compute_prf_curve(
                model,
                layer,
                loader,
                PERTURBATION_POINTS
            )


            all_results.extend(
                results
            )


        # add random

        for r in random_results:

            r["layer"]="random_baseline"


        all_results.extend(
            random_results
        )



        df=pd.DataFrame(
            all_results
        )

        save_path = os.path.join(
            SAVE_DIR,
            f"rq1_{dataset}_{arch}_convergence.xlsx"
        )


        df.to_excel(
            save_path,
            index=False
        )


        print(
            "Saved:",
            save_path
        )



        del model

        gc.collect()

        torch.cuda.empty_cache()



if __name__=="__main__":

    main()