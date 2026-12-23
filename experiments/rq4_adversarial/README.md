# RQ4 — Adversarial attacks

For Vision, generate shared correctly classified samples before FGSM and PGD; then compute adversarial functional distances. For NLP, generate AG News and MNLI adversarial prediction caches, then compute adversarial functional distances. Reuse the clean-function reference metrics from RQ3.

Run from the repository root using `run_experiment.py`. The listed files retain their original names for compatibility; their directory determines the manuscript RQ.

```bash
python run_experiment.py list rq4_adversarial
```

| Modality | Script | Type |
|---|---|---|
| vision | [rq4_adversarial_function_analysis.py](vision/rq4_adversarial_function_analysis.py) | Entry point |
| vision | [rq4_fgsm_attack.py](vision/rq4_fgsm_attack.py) | Entry point |
| vision | [rq4_pgd_attack.py](vision/rq4_pgd_attack.py) | Entry point |
| vision | [rq4_shared_correct_samples.py](vision/rq4_shared_correct_samples.py) | Entry point |
| nlp | [rq4_nlp_agnews_adversarial_prediction_cache.py](nlp/rq4_nlp_agnews_adversarial_prediction_cache.py) | Entry point |
| nlp | [rq4_nlp_mnli_adversarial_prediction_cache.py](nlp/rq4_nlp_mnli_adversarial_prediction_cache.py) | Entry point |
| nlp | [rq4_nlp_adversarial_function_analysis.py](nlp/rq4_nlp_adversarial_function_analysis.py) | Entry point |
