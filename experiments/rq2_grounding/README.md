# RQ2 — Grounding by design and function

Generate design and function pair manifests, then compute design grounding and functional distances. The six representation-based baseline implementations are not distributed; their archived pair-level scores can be supplied as statistical inputs. Use evaluation/final_correlations.py for the signed two-level functional correlations.

Run from the repository root using `run_experiment.py`. The listed files retain their original names for compatibility; their directory determines the manuscript RQ.

```bash
python run_experiment.py list rq2_grounding
```

| Modality | Script | Type |
|---|---|---|
| vision | [rq2_function_analysis_final.py](vision/rq2_function_analysis_final.py) | Entry point |
| vision | [rq2_function_pair_generator_fixed.py](vision/rq2_function_pair_generator_fixed.py) | Entry point |
| vision | [rq2_grounding_final.py](vision/rq2_grounding_final.py) | Entry point |
| vision | [rq2_grounding_pair_generator.py](vision/rq2_grounding_pair_generator.py) | Entry point |
| nlp | [rq2_nlp_function_analysis_final.py](nlp/rq2_nlp_function_analysis_final.py) | Entry point |
| nlp | [rq2_nlp_function_pair_generator.py](nlp/rq2_nlp_function_pair_generator.py) | Entry point |
| nlp | [rq2_nlp_grounding_final.py](nlp/rq2_nlp_grounding_final.py) | Entry point |
| nlp | [rq2_nlp_grounding_pair_generator.py](nlp/rq2_nlp_grounding_pair_generator.py) | Entry point |
