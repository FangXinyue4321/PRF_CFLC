# PRF-CFLC

Implementation accompanying the manuscript **Measuring neural network similarity through directional responses to parameter perturbations**.

This repository provides the perturbation response field (PRF), the corresponding model similarity measure (CFLC), and experimental code for computer vision and natural language processing. PRF estimates sample-wise directional changes in model output probabilities under repeated parameter perturbations. CFLC compares the directions of two models on matched reference inputs.

## Repository structure

| Directory | Contents |
|---|---|
| [`core/`](core/) | Parameter perturbation, inference, PRF estimation, CFLC, ILC, ILS, convergence |
| [`experiments/rq1_stability/`](experiments/rq1_stability/) | Stability, reproducibility and convergence |
| [`experiments/rq2_grounding/`](experiments/rq2_grounding/) | Grounding by design and function |
| [`experiments/rq3_distribution_shift/`](experiments/rq3_distribution_shift/) | Common corruptions and out-of-distribution evaluation |
| [`experiments/rq4_adversarial/`](experiments/rq4_adversarial/) | Adversarial evaluation |
| [`experiments/shared_clean/`](experiments/shared_clean/) | Clean PRF and prediction caches, pair generation, optional score-table merging |
| [`runtime/`](runtime/) | Modality-specific model builders, checkpoint loading and preprocessing |
| [`evaluation/`](evaluation/) | Final signed two-level correlation aggregation |
| [`tests/`](tests/) | CPU-only unit tests |

The six representation-based comparison methods (CKA, PWCCA, RSA, Procrustes, kNN-Jaccard and GULP) are not implemented or distributed in this repository. Their previously computed pair-level scores are external research data, used only for statistical verification. The five functional metrics and clean-function comparisons remain implemented. Vision and NLP retain their respective PRF/prediction cache implementations and data/model interfaces. Historical script names are retained to avoid breaking imports; the enclosing directory determines the manuscript RQ.

## Installation

The Vision and NLP experiments used separate Ubuntu 22.04.3 servers, each with one NVIDIA GeForce RTX 4090D, Python 3.10.8, PyTorch 2.1.2+cu121, torchvision 0.16.2+cu121, and CUDA runtime 12.1. The latest environment inventories are in [`docs/environment/`](docs/environment/). Use separate Python environments for the two modalities: their Hugging Face Hub versions differ. No Conda-specific workflow is required.

Install PyTorch and torchvision for your platform first (see the [PyTorch previous versions instructions](https://pytorch.org/get-started/previous-versions/)). On a compatible Linux/CUDA 12.1 machine:

```bash
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
# Choose ONE in the corresponding Python environment:
python -m pip install -r requirements-vision.txt
# OR
python -m pip install -r requirements-nlp.txt
```

For CPU-only core examples, install the CPU wheels instead (index URL `https://download.pytorch.org/whl/cpu`), then install `requirements.txt`. The requirements pin principal source dependencies from the latest server reports; they are not full lockfiles, and a fresh installation has not been verified on every platform. NLP experiments require the original vocabulary/tokenizer assets and, for synonym-based adversarial generation, the local NLTK WordNet corpus (`python -m nltk.downloader wordnet` if missing).

## Quick start: core algorithm

The core can be used directly with PyTorch models. The following example requires no external dataset or checkpoint. Use matched samples, in a fixed order, with the same output-class ordering for both models. Real experiments use the model-specific configurations in `runtime/`.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from core.prf import estimate_prf
from core.similarity import compute_cflc

torch.manual_seed(0)
x = torch.randn(32, 8)
y = torch.zeros(32, dtype=torch.long)
loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)
model_a = nn.Linear(8, 3).eval()
model_b = nn.Linear(8, 3).eval()
prf_a = estimate_prf(model_a, loader, "weight", K=10, zero_rate=0.1, device="cpu")
prf_b = estimate_prf(model_b, loader, "weight", K=10, zero_rate=0.1, device="cpu")
print(compute_cflc(prf_a, prf_b)["mean"])
```

The example illustrates the API only; it does not reproduce a paper experiment or specify the paper's perturbation hyperparameters.

Run the included tests and inspect experiment entry points from the repository root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
python run_experiment.py list
python run_experiment.py run vision experiments/rq1_stability/vision/convergence.py --dry-run
```

## Experimental inputs and execution

The repository does not distribute datasets, pretrained model checkpoints, training scripts, generated caches or paper plotting scripts. Prepare the corresponding datasets and checkpoints following the manuscript's experimental settings and the configurations in `runtime/{vision,nlp}/configs/`. The loaders expect an external input root containing `datasets/` and `saved_models/`. By default, the launcher uses the repository-local `external_data/` directory (ignored by Git). You can instead pass `--input-root` or set `PRF_INPUT_ROOT` to any location on your machine. Generated caches and experiment outputs use a separate workspace by default. Keep explicit script-level output overrides outside the input root. The launcher checks for overlapping input and modality workspace roots.

```text
PRF-CFLC/
├── core/
├── experiments/
├── runtime/
├── external_data/       # supplied locally, not distributed
│   ├── datasets/
│   └── saved_models/
└── results/             # created by the launcher
    ├── vision/
    └── nlp/
```

The external input root may be different on each server; it should contain the existing dataset and checkpoint directory structures. There is no fixed server path. `--input-root` overrides `PRF_INPUT_ROOT`; `--output-root` selects the common output base, and the launcher appends `vision` or `nlp`. Defaults are resolved relative to the repository, not the terminal's working directory. Existing cache filenames and subdirectories are preserved. Copy verified existing caches into the matching modality workspace only if their identity and ordering match; regenerate pair CSVs containing old absolute paths.

Run each experiment through `run_experiment.py` rather than executing the experiment files directly. The launcher isolates the two modalities' imports and output directories. Do not add both runtime directories to `PYTHONPATH`.

```bash
python run_experiment.py run vision experiments/rq1_stability/vision/convergence.py --input-root /path/to/external_inputs --output-root /path/to/experiment_outputs --dry-run
```

Remove `--dry-run` to execute when inputs are ready. Dry-run only checks the launcher entry, not model availability or GPU execution. The default output base is the repository's `results/` directory, with separate `vision/` and `nlp/` workspaces. Historical output subdirectory names are intentionally retained for compatibility. Do not use the original experimental results directory as a new workspace. Script-specific arguments can be passed after `--`; use absolute paths because the child process runs inside its modality runtime.

### Recommended execution order

1. **RQ1:** run `convergence.py`, `reproducibility.py` and `cross_strength.py` for each modality. The Vision numerical summary scripts consume the generated convergence workbooks.
2. **Shared clean reference:** generate PRF and prediction caches in `shared_clean/`. Run the RQ2 design/function pair generators and the shared extended pair generator.
3. **RQ2:** run design grounding and function analysis. Run the extended pair analysis in `shared_clean/`. For comparisons against the six representation-based methods, supply their archived pair-level scores from the research data. The optional Vision clean similarity master script only merges existing scores; it does not implement any representation-based method.
4. **RQ3:** for Vision, generate corruption predictions, compute functional distances and run the clean-function baseline. For NLP, generate AG News and MNLI corruption predictions, compute functional distances and run the clean-function baseline. For ANLI, generate prediction caches, verify label mappings, normalize them, and run `rq4_nlp_ood_function_analysis_normalized.py`. The mapping configuration is in `runtime/nlp/configs/anli_verified_label_mappings.json`. Verify its applicability to the checkpoints before writing normalized caches.
5. **RQ4:** for Vision, generate shared correctly classified samples, run FGSM and PGD, then compute adversarial functional distances. For NLP, generate AG News and MNLI adversarial prediction caches, then compute functional distances. Reuse the clean-function pair metrics produced in RQ3 for the final comparison.

Use `python run_experiment.py list <group> --modality <vision|nlp>` to locate exact script paths; see each experiment directory for its entry list. For ANLI normalization, the mapping path must be absolute:

```bash
python run_experiment.py run nlp experiments/rq3_distribution_shift/nlp/rq4_nlp_anli_cache_normalize.py -- --mapping-json "$PWD/runtime/nlp/configs/anli_verified_label_mappings.json"
```

The command above checks mappings without writing; add `--write` after verification. Fixed AG News corruption samples must be provided in the external `datasets/agnews_corruption` directory. The launcher uses a temporary private copy of the clean AG News data for this experiment. MNLI corruption and NLP adversarial generators write new data into the workspace. If reusing previous caches or fixed perturbed samples, verify model identity, sample order, class order, configuration and pair coverage first. Regenerate pair manifests if their absolute paths refer to a different machine.

## Final statistical analysis

```bash
python evaluation/final_correlations.py --workspace results --rq 2 --output results/final_rq2.xlsx
python evaluation/final_correlations.py --workspace results --rq 3 --output results/final_rq3.xlsx
python evaluation/final_correlations.py --workspace results --rq 4 --output results/final_rq4.xlsx
```

Set `--workspace` to the output base used by the launcher if it differs from `results`. Outputs must not already exist. These commands require the archived representation-based comparison scores in addition to CFLC and functional scores. See [Statistical inputs](docs/STATISTICAL_INPUTS.md) for the expected layout and worksheet names. No representation extraction or baseline implementation is required to aggregate existing scores.

The evaluation code matches pair identities, pools model pairs only within the relevant minimal experimental unit, and computes signed Spearman correlations. Overall, within-architecture and cross-architecture scopes are calculated independently where applicable. Eligible unit correlations are first averaged equally within each dataset, and dataset-level correlations are then averaged equally across datasets. Absolute values are taken only after signed aggregation for ranking. The workbook records unit-level correlations, dataset and family summaries, and the numbers of eligible units and datasets. Clean-function comparisons use their corresponding eligible units separately.

Some producer scripts also save intermediate diagnostic summaries. Use the final evaluation entry point rather than these diagnostic summaries for the final correlation aggregation. The statistical inputs are pair-level experiment workbooks in the expected workspace hierarchy, not arbitrary summary spreadsheets.

## Environment records

The latest Vision and NLP inventories, collected on 2026-12-22, replace earlier snapshots. See [Vision](docs/environment/vision_environment.md) and [NLP](docs/environment/nlp_environment.md). Hardware is recorded from the experimenter's confirmation. GPU detection was unavailable in the no-GPU collection sessions. The software inventory is not a full dependency lockfile. For a new inventory, run `python tools/check_environment.py --label vision` or `--label nlp` from the repository root using the Python interpreter used for experiments.

## Research data and scope

The research data are distributed separately from the source code. This package provides the proposed method, functional-metric experiments and statistical analysis, but does not distribute the six representation-based baseline implementations, original model checkpoints, training scripts, raw datasets, fixed perturbed samples or final research-data workbooks. The archived pair-level scores support statistical verification when supplied in the expected schema. Regenerating the six representation-based scores requires an independent implementation and the corresponding experimental inputs. The CPU tests and example validate basic functionality but do not constitute a full end-to-end GPU reproduction.
