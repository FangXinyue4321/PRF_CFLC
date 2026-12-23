#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ2 NLP PRF Cache Generation

NLP-only replacement for the old vision-oriented RQ2 PRF cache script.

Scans:
  AG News: LSTM / GRU (*.pth recursively)
  MNLI   : BERT / ALBERT (Hugging Face checkpoint directories recursively)

Outputs are mirrored below <workspace>/saved_prfs.
Existing PRF caches are skipped before model loading.
"""
from project_paths import legacy_path, input_root, runtime_root

import gc
from pathlib import Path

import numpy as np
import torch

from models.loader import load_model_from_path
from analysis.inference import inference
from perturbation.weight_perturbation import apply_weight_ablation, restore_weight
from configs.perturbation_config import ZERO_RATE, K
from configs.layer_config import LAYERS


MODEL_ROOT = Path(legacy_path('saved_models'))
PRF_ROOT = Path(legacy_path('saved_prfs'))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

AGNEWS_BATCH_SIZE = 256
MNLI_BATCH_SIZE = 64
NUM_WORKERS = 4
PIN_MEMORY = True


NLP_MODEL_SPECS = [
    {
        "dataset_name": "agnews",
        "folder_name": "lstm",
        "architecture": "lstm",
        "checkpoint_type": "pth",
        "split": "test",
        "tokenizer_path": None,
    },
    {
        "dataset_name": "agnews",
        "folder_name": "gru",
        "architecture": "gru",
        "checkpoint_type": "pth",
        "split": "test",
        "tokenizer_path": None,
    },
    {
        "dataset_name": "mnli",
        "folder_name": "bert_base_uncased",
        "architecture": "bert",
        "checkpoint_type": "hf_dir",
        "split": "validation_matched",
        "tokenizer_path": (
            legacy_path('saved_models/mnli/bert_base_uncased/aug1/model1/final_model')
        ),
    },
    {
        "dataset_name": "mnli",
        "folder_name": "albert_base_v2",
        "architecture": "albert",
        "checkpoint_type": "hf_dir",
        "split": "validation_matched",
        "tokenizer_path": (
            legacy_path('saved_models/mnli/albert_base_v2/aug1/model1/final_model')
        ),
    },
]


if not MODEL_ROOT.exists():
    raise FileNotFoundError(f"Model root does not exist: {MODEL_ROOT}")

PRF_ROOT.mkdir(parents=True, exist_ok=True)


def describe_preprocessing(dataset_name, architecture):
    if dataset_name == "agnews":
        return "AG News local vocab/tokenizer; max_length=128; deterministic test loader"
    if dataset_name == "mnli" and architecture == "bert":
        return "BERT local tokenizer; sentence-pair tokenization; validation_matched"
    if dataset_name == "mnli" and architecture == "albert":
        return "ALBERT local tokenizer; sentence-pair tokenization; validation_matched"
    return "project NLP preprocessing"


def infer_augmentation(checkpoint_path):
    """Preserve old cache metadata schema for downstream compatibility."""
    for name in ("aug1", "aug2"):
        if name in checkpoint_path.parts:
            return name
    return "none"


def is_hf_checkpoint_dir(path):
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    return any(
        (path / filename).is_file()
        for filename in ("model.safetensors", "pytorch_model.bin")
    )


def discover_nlp_model_jobs():
    jobs = []

    for spec in NLP_MODEL_SPECS:
        architecture_root = (
            MODEL_ROOT / spec["dataset_name"] / spec["folder_name"]
        )

        if not architecture_root.exists():
            print(f"[WARNING] Missing architecture folder: {architecture_root}")
            continue

        if spec["checkpoint_type"] == "pth":
            checkpoints = sorted(architecture_root.rglob("*.pth"))

        elif spec["checkpoint_type"] == "hf_dir":
            checkpoints = []
            if is_hf_checkpoint_dir(architecture_root):
                checkpoints.append(architecture_root)
            checkpoints.extend(
                sorted(
                    path
                    for path in architecture_root.rglob("*")
                    if is_hf_checkpoint_dir(path)
                )
            )
        else:
            raise ValueError(
                f"Unsupported checkpoint type: {spec['checkpoint_type']}"
            )

        for checkpoint_path in checkpoints:
            job = dict(spec)
            job["checkpoint_path"] = checkpoint_path
            job["augmentation"] = infer_augmentation(checkpoint_path)
            jobs.append(job)

    return jobs


def resolve_param_name(model, architecture):
    """Use the RQ1-configured classifier parameter for RQ2."""
    parameter_names = {name for name, _ in model.named_parameters()}

    if architecture in LAYERS and "classifier" in LAYERS[architecture]:
        configured = LAYERS[architecture]["classifier"]["parameter"]
        if configured not in parameter_names:
            raise ValueError(
                "Configured classifier parameter not found.\n"
                f"Architecture: {architecture}\n"
                f"Configured  : {configured}"
            )
        return configured

    for candidate in (
        "fc.weight",
        "classifier.weight",
        "head.weight",
        "linear.weight",
    ):
        if candidate in parameter_names:
            return candidate

    raise ValueError(
        f"Could not resolve classifier parameter for {architecture}"
    )


def get_output_path(checkpoint_path):
    relative = checkpoint_path.relative_to(MODEL_ROOT)

    if checkpoint_path.is_file():
        filename = f"{checkpoint_path.stem}_prf.npz"
        return PRF_ROOT / relative.parent / filename

    filename = f"{checkpoint_path.name}_prf.npz"
    return PRF_ROOT / relative.parent / filename


def build_loader(job):
    dataset_name = job["dataset_name"]
    split = job["split"]

    if dataset_name == "agnews":
        from datasets.agnews import get_dataloader

        return get_dataloader(
            split=split,
            shuffle=False,
            batch_size=AGNEWS_BATCH_SIZE,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
        )

    if dataset_name == "mnli":
        from datasets.mnli import get_dataloader

        tokenizer_path = Path(job["tokenizer_path"])
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Tokenizer path does not exist: {tokenizer_path}"
            )

        return get_dataloader(
            split=split,
            tokenizer_path=str(tokenizer_path),
            shuffle=False,
            batch_size=MNLI_BATCH_SIZE,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
        )

    raise ValueError(f"Unsupported NLP dataset: {dataset_name}")


def estimate_prf_nlp(model, data_loader, param_name, original_probs):
    """Same PRF definition used by the NLP RQ1 experiments."""
    response_sum = np.zeros_like(original_probs, dtype=np.float32)

    for k in range(K):
        print(f"      Perturbation {k + 1}/{K}", end="\r")

        backup = apply_weight_ablation(
            model,
            param_name,
            ZERO_RATE,
        )

        try:
            perturbed_probs = inference(
                model,
                data_loader,
                DEVICE,
            )
        finally:
            restore_weight(
                model,
                param_name,
                backup,
            )

        response_sum += (
            perturbed_probs - original_probs
        ).astype(np.float32)

    print()

    direction = response_sum / float(K)
    norms = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = direction / (norms + 1e-12)

    return direction.astype(np.float32)


def save_prf_cache(
    output_path,
    prf,
    checkpoint_path,
    dataset_name,
    architecture,
    folder_name,
    augmentation,
    param_name,
    batch_size,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.parent / f"{output_path.stem}.tmp.npz"

    np.savez_compressed(
        temp_path,
        prf=prf,
        dataset=dataset_name,
        architecture=architecture,
        architecture_folder=folder_name,
        augmentation=augmentation,
        param_name=param_name,
        zero_rate=np.float32(ZERO_RATE),
        K=np.int32(K),
        preprocessing=describe_preprocessing(dataset_name, architecture),
        batch_size=np.int32(batch_size),
        model_path=str(checkpoint_path),
    )

    temp_path.replace(output_path)


def process_one_model(job, data_loader):
    dataset_name = job["dataset_name"]
    architecture = job["architecture"]
    folder_name = job["folder_name"]
    augmentation = job["augmentation"]
    checkpoint_path = job["checkpoint_path"]

    output_path = get_output_path(checkpoint_path)
    relative_checkpoint = checkpoint_path.relative_to(MODEL_ROOT)
    relative_output = output_path.relative_to(PRF_ROOT)

    if output_path.exists():
        print(f"[SKIP] {relative_checkpoint}")
        return "skipped"

    print("\n" + "=" * 76)
    print(f"Processing   : {relative_checkpoint}")
    print(f"Output       : {relative_output}")
    print(f"Dataset      : {dataset_name}")
    print(f"Architecture : {architecture}")
    print(f"Folder       : {folder_name}")
    print(f"Condition    : {augmentation}")
    print(f"K            : {K}")
    print(f"Zero rate    : {ZERO_RATE}")
    print("=" * 76)

    model = None

    try:
        print("[1/4] Loading model...")
        model = load_model_from_path(
            dataset_name=dataset_name,
            architecture=architecture,
            checkpoint_path=str(checkpoint_path),
            device=DEVICE,
        )

        print("[2/4] Resolving RQ2 classifier layer...")
        param_name = resolve_param_name(model, architecture)
        print(f"      Resolved layer: {param_name}")

        print("[3/4] Computing original predictions...")
        original_probs = inference(
            model,
            data_loader,
            DEVICE,
        ).astype(np.float32)
        print(f"      Original shape: {original_probs.shape}")

        print("[4/4] Estimating PRF...")
        prf = estimate_prf_nlp(
            model=model,
            data_loader=data_loader,
            param_name=param_name,
            original_probs=original_probs,
        )

        if prf.ndim != 2:
            raise ValueError(f"Expected 2D PRF, got {prf.shape}")

        if prf.shape != original_probs.shape:
            raise ValueError(
                "PRF/original prediction shape mismatch: "
                f"{prf.shape} vs {original_probs.shape}"
            )

        actual_batch_size = getattr(data_loader, "batch_size", None)
        if actual_batch_size is None:
            actual_batch_size = -1

        save_prf_cache(
            output_path=output_path,
            prf=prf,
            checkpoint_path=checkpoint_path,
            dataset_name=dataset_name,
            architecture=architecture,
            folder_name=folder_name,
            augmentation=augmentation,
            param_name=param_name,
            batch_size=actual_batch_size,
        )

        print(f"[DONE] PRF shape: {prf.shape}")
        print(f"[SAVED] {output_path}")
        return "success"

    except Exception as e:
        print(f"\n[ERROR] Failed: {relative_checkpoint}")
        print(f"        {type(e).__name__}: {e}")
        return "failed"

    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    print("\n" + "=" * 76)
    print("RQ2 NLP PRF CACHE GENERATION")
    print("=" * 76)
    print(f"Model root : {MODEL_ROOT}")
    print(f"PRF root   : {PRF_ROOT}")
    print(f"K          : {K}")
    print(f"Zero rate  : {ZERO_RATE}")
    print(f"AGNews bs  : {AGNEWS_BATCH_SIZE}")
    print(f"MNLI bs    : {MNLI_BATCH_SIZE}")
    print(f"Workers    : {NUM_WORKERS}")
    print(f"Device     : {DEVICE}")
    print("\nScanning NLP model families only...")

    jobs = discover_nlp_model_jobs()

    dataset_counts = {}
    architecture_counts = {}

    for job in jobs:
        dataset_name = job["dataset_name"]
        architecture = job["architecture"]
        dataset_counts[dataset_name] = dataset_counts.get(dataset_name, 0) + 1
        key = (dataset_name, architecture)
        architecture_counts[key] = architecture_counts.get(key, 0) + 1

    print("\n" + "=" * 76)
    print("DISCOVERY SUMMARY")
    print("=" * 76)
    print(f"Total NLP checkpoints: {len(jobs)}")

    print("\nBy dataset:")
    for dataset_name, count in sorted(dataset_counts.items()):
        print(f"  {dataset_name}: {count}")

    print("\nBy dataset / architecture:")
    for (dataset_name, architecture), count in sorted(architecture_counts.items()):
        print(f"  {dataset_name} / {architecture}: {count}")

    print("\nDiscovered checkpoints:")
    for job in jobs:
        rel = job["checkpoint_path"].relative_to(MODEL_ROOT)
        print(f"  - {rel}")
    print("=" * 76)

    jobs_by_group = {}
    for job in jobs:
        key = (job["dataset_name"], job["architecture"])
        jobs_by_group.setdefault(key, []).append(job)

    total_success = 0
    total_skipped = 0
    total_failed = 0
    failed_models = []

    for (dataset_name, architecture) in sorted(jobs_by_group):
        group_jobs = jobs_by_group[(dataset_name, architecture)]

        print("\n" + "=" * 76)
        print(f"GROUP       : {dataset_name} / {architecture}")
        print(f"Checkpoints : {len(group_jobs)}")
        print("=" * 76)

        data_loader = None

        try:
            data_loader = build_loader(group_jobs[0])
            print(f"Evaluation split : {group_jobs[0]['split']}")
            print(f"Actual batch     : {getattr(data_loader, 'batch_size', None)}")
            print(f"Evaluation size  : {len(data_loader.dataset)}")

            for index, job in enumerate(group_jobs, start=1):
                print(f"\n>>> GROUP MODEL {index}/{len(group_jobs)}")
                result = process_one_model(job, data_loader)

                if result == "success":
                    total_success += 1
                elif result == "skipped":
                    total_skipped += 1
                else:
                    total_failed += 1
                    failed_models.append(
                        str(job["checkpoint_path"].relative_to(MODEL_ROOT))
                    )

        except Exception as e:
            print("\n[ERROR] Could not build/process group:")
            print(f"        {dataset_name} / {architecture}")
            print(f"        {type(e).__name__}: {e}")

            for job in group_jobs:
                rel = str(job["checkpoint_path"].relative_to(MODEL_ROOT))
                if rel not in failed_models:
                    failed_models.append(rel)
                    total_failed += 1

        finally:
            if data_loader is not None:
                del data_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n" + "=" * 76)
    print("RQ2 NLP PRF CACHE GENERATION FINISHED")
    print("=" * 76)
    print(f"Total   : {len(jobs)}")
    print(f"Success : {total_success}")
    print(f"Skipped : {total_skipped}")
    print(f"Failed  : {total_failed}")

    if failed_models:
        print("\nFailed checkpoints:")
        for path in failed_models:
            print(f"  - {path}")

    print("=" * 76)


if __name__ == "__main__":
    main()
