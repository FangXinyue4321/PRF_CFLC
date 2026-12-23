# Model collection utilities

Optional model inventory tools. These do not train models.

Run from the repository root using `run_experiment.py`. The listed files retain their original names for compatibility; their directory determines the manuscript RQ.

```bash
python run_experiment.py list support
```

| Modality | Script | Type |
|---|---|---|
| vision | [scan_model_collection.py](vision/scan_model_collection.py) | Entry point |
| nlp | [scan_model_collection.py](nlp/scan_model_collection.py) | Entry point |
