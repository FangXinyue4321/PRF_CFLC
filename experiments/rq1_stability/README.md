# RQ1 — Stability and reproducibility

Run convergence, reproducibility, and cross_strength for each modality. The two Vision convergence summary scripts consume the convergence workbooks in the Vision RQ1 output directory. No paper plotting scripts are included.

Run from the repository root using `run_experiment.py`. The listed files retain their original names for compatibility; their directory determines the manuscript RQ.

```bash
python run_experiment.py list rq1_stability
```

| Modality | Script | Type |
|---|---|---|
| vision | [convergence.py](vision/convergence.py) | Entry point |
| vision | [cross_strength.py](vision/cross_strength.py) | Entry point |
| vision | [reproducibility.py](vision/reproducibility.py) | Entry point |
| nlp | [convergence.py](nlp/convergence.py) | Entry point |
| nlp | [reproducibility.py](nlp/reproducibility.py) | Entry point |
| nlp | [cross_strength.py](nlp/cross_strength.py) | Entry point |
| vision | [rq1_convergence_summary.py](vision/rq1_convergence_summary.py) | Entry point |
| vision | [rq1_convergence_threshold_statistics.py](vision/rq1_convergence_threshold_statistics.py) | Entry point |
