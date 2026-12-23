# Shared clean-reference computations

Generate clean PRF and prediction caches; generate extended pairs after the relevant RQ2 manifests; compute extended pair-level CFLC and functional scores. Representation-based baseline implementations and their dedicated cache/adapter scripts are not distributed. The optional Vision clean similarity master reads and merges existing score tables only; it does not compute the six representation-based metrics.

Run from the repository root using `run_experiment.py`. The listed files retain their original names for compatibility; their directory determines the manuscript RQ.

```bash
python run_experiment.py list shared_clean
```

| Modality | Script | Type |
|---|---|---|
| vision | [prediction_cache_fixed_all_rq2.py](vision/prediction_cache_fixed_all_rq2.py) | Entry point |
| vision | [prf_cache_fixed_all_rq2.py](vision/prf_cache_fixed_all_rq2.py) | Entry point |
| vision | [rq3_function_extended_analysis.py](vision/rq3_function_extended_analysis.py) | Entry point |
| vision | [rq3_function_extended_pair_generator.py](vision/rq3_function_extended_pair_generator.py) | Entry point |
| vision | [rq4_clean_similarity_master.py](vision/rq4_clean_similarity_master.py) | Entry point |
| nlp | [prediction_cache_nlp_rq2.py](nlp/prediction_cache_nlp_rq2.py) | Entry point |
| nlp | [prf_cache_nlp_rq2.py](nlp/prf_cache_nlp_rq2.py) | Entry point |
| nlp | [rq3_nlp_function_extended_analysis.py](nlp/rq3_nlp_function_extended_analysis.py) | Entry point |
| nlp | [rq3_nlp_function_extended_pair_generator.py](nlp/rq3_nlp_function_extended_pair_generator.py) | Entry point |
