# Statistical verification with archived pair-level scores

The final statistical implementation in `evaluation/final_correlations.py` is unchanged.
It reads scores, not model representations. The six representation-based methods
are included as score-column names only, so their existing results can be compared
with CFLC using the same eligibility, signed Spearman correlation, dataset-level
averaging and ranking procedure. The five functional measures are still implemented
in the experiment scripts.

## Expected workspace layout

Use `--workspace` to point to a separate directory with `vision/` and `nlp/`
subdirectories. For each modality, prepare the following Excel files from the
archived pair-level data. In the table, `{suffix}` is empty for Vision and `_nlp`
for NLP. The paths are relative to the corresponding modality workspace.

| File | Worksheet | Use |
|---|---|---|
| `rq2/function_prf_results{suffix}.xlsx` | `pair_results` | RQ2 clean scores |
| `rq3/function_extended_results{suffix}.xlsx` | `pair_results` | RQ3/RQ4 clean scores |
| `rq4/cka_results{suffix}.xlsx` | `function_pairs` (RQ2), `extended_pairs` (RQ3/RQ4) | CKA |
| `rq4/pwcca_results{suffix}.xlsx` | same | PWCCA |
| `rq4/rsa_results{suffix}.xlsx` | same | RSA |
| `rq4/procrustes_results{suffix}.xlsx` | same | Procrustes_similarity |
| `rq4/knn_jaccard_results{suffix}.xlsx` | same | kNN_Jaccard |
| `rq4/gulp_results{suffix}.xlsx` | same | GULP_similarity |
| `rq4/clean_function_vision/vision_clean_pair_metrics.xlsx` | `clean_pair_metrics` | Vision clean functional comparison |
| `rq4/clean_function_baseline_nlp.xlsx` | `clean_pair_metrics` | NLP clean functional comparison |
| `rq4/corruption_function_results{suffix}.xlsx` | `pair_results` | RQ3 corruption targets |
| `rq4/ood_function_results_nlp.xlsx` | `pair_results` | RQ3 NLP OOD targets |
| `rq4/adversarial_function_results{suffix}.xlsx` | `pair_results` | RQ4 adversarial targets |

Each score table must preserve the original `dataset` and `pair_id` identifiers
and the identity metadata where present. The clean scores need `CFLC`; the
comparison files need the respective score column shown above. Functional
tables contain `accuracy_difference`, `correctness_disagreement`,
`hard_prediction_disagreement`, `confusion_js_divergence` and `js_divergence`.
Preserve `same_architecture` and all applicable condition columns for
independent overall/within/cross calculations. For the exact condition keys,
see `one_modality()` in `evaluation/final_correlations.py`.

The research-data workbooks may organize the same scores under different
filenames or sheets. If so, export/rearrange the pair-level data to this layout
without changing scores, identifiers, pair coverage or condition metadata.
The statistical entry point does not automatically translate arbitrary
research-data workbook layouts. The data repository is separate from this
source archive.

Example (from repository root):

```bash
python evaluation/final_correlations.py --workspace /path/to/score_workspace --rq 3 --output results/final_rq3.xlsx
```

Repeat with `--rq 2` or `--rq 4` as appropriate. For one modality, pass
`--modality vision` or `--modality nlp`. RQ1 numerical summary scripts are
provided separately in `experiments/rq1_stability/`.
