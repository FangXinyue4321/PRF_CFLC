# RQ3 — Distribution shift

Generate corruption prediction caches, then compute pair-level functional distances and clean-function reference metrics. For NLP, generate ANLI predictions, verify/normalize label mappings, and use the normalized OOD analysis. See the root README for order and prerequisites.

Run from the repository root using `run_experiment.py`. The listed files retain their original names for compatibility; their directory determines the manuscript RQ.

```bash
python run_experiment.py list rq3_distribution_shift
```

| Modality | Script | Type |
|---|---|---|
| vision | [rq3_vision_clean_function_baseline.py](vision/rq3_vision_clean_function_baseline.py) | Entry point |
| vision | [rq4_corruption_function_analysis.py](vision/rq4_corruption_function_analysis.py) | Entry point |
| vision | [rq4_corruption_prediction_cache.py](vision/rq4_corruption_prediction_cache.py) | Entry point |
| nlp | [rq3_nlp_clean_function_baseline.py](nlp/rq3_nlp_clean_function_baseline.py) | Entry point |
| nlp | [rq4_nlp_agnews_corruption_prediction_cache.py](nlp/rq4_nlp_agnews_corruption_prediction_cache.py) | Entry point |
| nlp | [rq4_nlp_anli_cache_normalize.py](nlp/rq4_nlp_anli_cache_normalize.py) | Entry point |
| nlp | [rq4_nlp_anli_prediction_cache.py](nlp/rq4_nlp_anli_prediction_cache.py) | Entry point |
| nlp | [rq4_nlp_corruption_function_analysis.py](nlp/rq4_nlp_corruption_function_analysis.py) | Entry point |
| nlp | [rq4_nlp_mnli_corruption_prediction_cache.py](nlp/rq4_nlp_mnli_corruption_prediction_cache.py) | Entry point |
| nlp | [rq4_nlp_ood_function_analysis_normalized.py](nlp/rq4_nlp_ood_function_analysis_normalized.py) | Entry point |
