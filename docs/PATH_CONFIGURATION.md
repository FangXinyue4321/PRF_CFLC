# Path configuration

The repository no longer assumes the original AutoDL directory.

## Input root

The input root contains external datasets and checkpoints:

```text
external_data/              # default, Git-ignored
├── datasets/
└── saved_models/
```

Use another directory if preferred:

```bash
python run_experiment.py run vision experiments/rq1_stability/vision/convergence.py \
  --input-root /path/to/inputs --output-root /path/to/outputs --dry-run
```

Or set `PRF_INPUT_ROOT` in the shell before running the launcher. The command-line option takes precedence over the environment variable.

## Output root

The default output base is `<repository>/results/`; the launcher creates separate `vision/` and `nlp/` workspaces below it. You may override this with `--output-root`. Keep the output root separate from the input root to avoid modifying datasets or checkpoints.

All paths are handled with `pathlib`, so absolute paths appropriate to Linux, macOS, or Windows can be supplied. Use quotes around paths containing spaces.
