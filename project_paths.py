"""Resolve legacy path buckets without mixing modalities or overwriting old results.
Use the launcher to set the workspace and input root. Existing file names and
relative cache formats are intentionally retained for reproducibility.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent

def input_root():
    return str(Path(os.environ.get('PRF_INPUT_ROOT', REPO / 'external_data')).expanduser().resolve())

def workspace_root():
    return Path(os.environ['PRF_WORKSPACE']).expanduser().resolve()

def runtime_root():
    return str(REPO / 'runtime' / os.environ['PRF_MODALITY'])

def legacy_path(relative):
    """Data and checkpoint inputs stay external; every generated bucket is local."""
    rel = Path(relative)
    if not rel.parts or rel.is_absolute() or rel.drive or '..' in rel.parts:
        raise ValueError(relative)
    base = Path(input_root()) if rel.parts and rel.parts[0] in ('datasets','saved_models') else workspace_root()
    return str(base / rel)


def dataset_root():
    return os.environ.get("PRF_PRIVATE_DATASET_ROOT", str(Path(input_root()) / "datasets"))
