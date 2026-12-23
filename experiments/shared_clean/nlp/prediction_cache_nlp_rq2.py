#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ2 NLP Function Prediction Cache Generation

Purpose
-------
Generate prediction/function caches for the NLP models only.

Supported NLP families
----------------------
AG News:
    saved_models/agnews/lstm/**
    saved_models/agnews/gru/**

MNLI:
    saved_models/mnli/bert_base_uncased/**
    saved_models/mnli/albert_base_v2/**

Checkpoint support
------------------
1. LSTM / GRU:
       recursively scan every *.pth checkpoint

2. BERT / ALBERT:
       recursively scan every Hugging Face checkpoint directory that
       contains config.json and either model.safetensors or pytorch_model.bin

Cached quantities
-----------------
For each model checkpoint:
    - probabilities
    - predicted labels
    - ground-truth labels
    - accuracy

Important
---------
- NLP only.
- Existing prediction caches are skipped before loading the model.
- Prediction caches are model-output caches and therefore are not tied to
  an internal layer. The companion PRF cache uses:
      LSTM   -> fc.weight
      GRU    -> fc.weight
      BERT   -> classifier.weight
      ALBERT -> classifier.weight
- Uses the same NLP model discovery rules as prf_cache_nlp_rq2.py.
- Supports tuple/list batches and Hugging Face BatchEncoding batches.
"""
from project_paths import legacy_path, input_root, runtime_root

import gc
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from models.loader import load_model_from_path


MODEL_ROOT = Path(legacy_path('saved_models'))
PREDICTION_ROOT = Path(legacy_path('saved_predictions'))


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


AGNEWS_BATCH_SIZE = 256
MNLI_BATCH_SIZE = 64
NUM_WORKERS = 4
PIN_MEMORY = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


if not MODEL_ROOT.exists():
    raise FileNotFoundError(f"Model root does not exist:\n{MODEL_ROOT}")

PREDICTION_ROOT.mkdir(parents=True, exist_ok=True)


def describe_preprocessing(dataset_name, architecture):
    if dataset_name == "agnews":
        return (
            "Project AG News tokenizer/vocabulary; "
            "max_length=128; deterministic test loader"
        )

    if dataset_name == "mnli" and architecture == "bert":
        return (
            "BERT tokenizer from local final_model; "
            "sentence-pair tokenization; validation_matched"
        )

    if dataset_name == "mnli" and architecture == "albert":
        return (
            "ALBERT tokenizer from local final_model; "
            "sentence-pair tokenization; validation_matched"
        )

    return "project NLP dataset loader"


def infer_augmentation(checkpoint_path):
    parts = set(checkpoint_path.parts)
    for name in ("aug1", "aug2"):
        if name in parts:
            return name
    return "none"


def is_hf_checkpoint_dir(path):
    if not path.is_dir():
        return False
    if not (path / "config.json").is_file():
        return False
    return any(
        p.is_file()
        for p in (
            path / "model.safetensors",
            path / "pytorch_model.bin",
        )
    )


def discover_nlp_model_jobs():
    jobs = []

    for spec in NLP_MODEL_SPECS:
        architecture_root = (
            MODEL_ROOT / spec["dataset_name"] / spec["folder_name"]
        )

        if not architecture_root.exists():
            print("[WARNING] NLP architecture folder does not exist and will be skipped:")
            print(f"          {architecture_root}")
            continue

        if spec["checkpoint_type"] == "pth":
            checkpoints = sorted(architecture_root.rglob("*.pth"))
        elif spec["checkpoint_type"] == "hf_dir":
            checkpoints = sorted(
                path
                for path in architecture_root.rglob("*")
                if is_hf_checkpoint_dir(path)
            )
            if is_hf_checkpoint_dir(architecture_root):
                checkpoints = [architecture_root, *checkpoints]
        else:
            raise ValueError(
                f"Unsupported checkpoint type: {spec['checkpoint_type']}"
            )

        for checkpoint_path in checkpoints:
            jobs.append(
                {
                    **spec,
                    "checkpoint_path": checkpoint_path,
                    "augmentation": infer_augmentation(checkpoint_path),
                }
            )

    return jobs


def get_output_path(checkpoint_path):
    relative_path = checkpoint_path.relative_to(MODEL_ROOT)

    if checkpoint_path.is_file():
        return (
            PREDICTION_ROOT
            / relative_path.parent
            / f"{checkpoint_path.stem}_predictions.npz"
        )

    return (
        PREDICTION_ROOT
        / relative_path.parent
        / f"{checkpoint_path.name}_predictions.npz"
    )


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
                f"Configured tokenizer path does not exist:\n{tokenizer_path}"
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


def extract_logits(output):
    if torch.is_tensor(output):
        return output

    if hasattr(output, "logits"):
        return output.logits

    if isinstance(output, Mapping):
        if "logits" not in output:
            raise KeyError("Model output mapping does not contain 'logits'.")
        return output["logits"]

    if isinstance(output, (tuple, list)):
        if len(output) == 0:
            raise ValueError("Model returned an empty tuple/list.")
        return output[0]

    raise TypeError(f"Unsupported model output type: {type(output)}")


@torch.no_grad()
def predict_model(model, data_loader, device):
    model.eval()

    all_probs = []
    all_labels = []

    for batch in data_loader:
        # Hugging Face BatchEncoding / dict
        if isinstance(batch, Mapping):
            if "labels" in batch:
                label_tensor = batch["labels"]
            elif "label" in batch:
                label_tensor = batch["label"]
            else:
                raise KeyError(
                    "Transformer batch does not contain 'labels' or 'label'."
                )

            if not torch.is_tensor(label_tensor):
                label_tensor = torch.as_tensor(label_tensor)

            batch_labels = label_tensor.detach().cpu().numpy()

            model_inputs = {}
            for key, value in batch.items():
                if key in {"labels", "label"}:
                    continue
                if torch.is_tensor(value):
                    value = value.to(device, non_blocking=True)
                model_inputs[key] = value

            logits = extract_logits(model(**model_inputs))

        # AG News RNN: (input_ids, lengths, labels)
        elif isinstance(batch, (tuple, list)):
            if len(batch) != 3:
                raise ValueError(
                    "Expected AG News RNN batch "
                    f"(input_ids, lengths, labels), got length {len(batch)}."
                )

            input_ids, lengths, label_tensor = batch
            input_ids = input_ids.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            batch_labels = label_tensor.detach().cpu().numpy()

            logits = extract_logits(model(input_ids, lengths))

        else:
            raise TypeError(
                f"Unsupported DataLoader batch type: {type(batch)}"
            )

        if not torch.is_tensor(logits):
            raise TypeError("Extracted logits are not a torch.Tensor.")

        if logits.ndim != 2:
            raise ValueError(
                "Expected classification logits with shape (N, C), "
                f"got: {tuple(logits.shape)}"
            )

        probs = torch.softmax(logits, dim=1)
        all_probs.append(
            probs.detach().cpu().numpy().astype(np.float32)
        )
        all_labels.append(np.asarray(batch_labels).reshape(-1))

    if not all_probs:
        raise RuntimeError("DataLoader produced no batches.")

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0).astype(np.int64)
    predictions = np.argmax(probs, axis=1).astype(np.int64)

    return probs, predictions, labels


def compute_accuracy(predictions, labels):
    if predictions.shape != labels.shape:
        raise ValueError(
            "Prediction / label shape mismatch: "
            f"{predictions.shape} vs {labels.shape}"
        )
    return float(np.mean(predictions == labels))


def save_prediction_cache(
    output_path,
    probs,
    predictions,
    labels,
    accuracy,
    checkpoint_path,
    dataset_name,
    architecture,
    folder_name,
    augmentation,
    batch_size,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.parent / f"{output_path.stem}.tmp.npz"

    np.savez_compressed(
        temp_path,
        probs=probs,
        predictions=predictions,
        labels=labels,
        accuracy=np.float32(accuracy),
        dataset=dataset_name,
        architecture=architecture,
        architecture_folder=folder_name,
        augmentation=augmentation,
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
    relative_output = output_path.relative_to(PREDICTION_ROOT)

    if output_path.exists():
        print(f"[SKIP] {relative_checkpoint}")
        return "skipped"

    print()
    print("=" * 76)
    print(f"Processing   : {relative_checkpoint}")
    print(f"Output       : {relative_output}")
    print(f"Dataset      : {dataset_name}")
    print(f"Architecture : {architecture}")
    print(f"Folder       : {folder_name}")
    print(f"Condition    : {augmentation}")
    print("=" * 76)

    model = None

    try:
        print("[1/3] Loading model...")
        model = load_model_from_path(
            dataset_name=dataset_name,
            architecture=architecture,
            checkpoint_path=str(checkpoint_path),
            device=DEVICE,
        )

        print("[2/3] Running prediction inference...")
        probs, predictions, labels = predict_model(
            model=model,
            data_loader=data_loader,
            device=DEVICE,
        )

        if probs.ndim != 2:
            raise ValueError(
                f"Expected probability matrix with 2 dimensions, got: {probs.shape}"
            )
        if probs.shape[0] != labels.shape[0]:
            raise ValueError(
                "Prediction / label sample-count mismatch: "
                f"{probs.shape[0]} vs {labels.shape[0]}"
            )
        if predictions.shape[0] != labels.shape[0]:
            raise ValueError("Hard prediction / label sample-count mismatch.")

        accuracy = compute_accuracy(predictions, labels)
        print(f"Accuracy: {accuracy:.6f}")

        print("[3/3] Saving prediction cache...")
        actual_batch_size = getattr(data_loader, "batch_size", None)
        if actual_batch_size is None:
            actual_batch_size = -1

        save_prediction_cache(
            output_path=output_path,
            probs=probs,
            predictions=predictions,
            labels=labels,
            accuracy=accuracy,
            checkpoint_path=checkpoint_path,
            dataset_name=dataset_name,
            architecture=architecture,
            folder_name=folder_name,
            augmentation=augmentation,
            batch_size=actual_batch_size,
        )

        print(f"[DONE] Probability shape: {probs.shape}")
        print(f"[DONE] Prediction shape : {predictions.shape}")
        print(f"[DONE] Label shape      : {labels.shape}")
        print(f"[SAVED] {output_path}")

        return "success"

    except Exception as e:
        print()
        print(f"[ERROR] Failed: {relative_checkpoint}")
        print(f"        {type(e).__name__}: {e}")
        return "failed"

    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    print()
    print("=" * 76)
    print("RQ2 NLP FUNCTION PREDICTION CACHE GENERATION")
    print("=" * 76)
    print(f"Model root      : {MODEL_ROOT}")
    print(f"Prediction root : {PREDICTION_ROOT}")
    print(f"AGNews batch    : {AGNEWS_BATCH_SIZE}")
    print(f"MNLI batch      : {MNLI_BATCH_SIZE}")
    print(f"Num workers     : {NUM_WORKERS}")
    print(f"Device          : {DEVICE}")
    print()
    print("Scanning NLP model families only...")

    jobs = discover_nlp_model_jobs()

    dataset_counts = {}
    architecture_counts = {}

    for job in jobs:
        dataset_name = job["dataset_name"]
        architecture = job["architecture"]
        dataset_counts[dataset_name] = dataset_counts.get(dataset_name, 0) + 1
        key = (dataset_name, architecture)
        architecture_counts[key] = architecture_counts.get(key, 0) + 1

    print()
    print("=" * 76)
    print("DISCOVERY SUMMARY")
    print("=" * 76)
    print(f"Total NLP checkpoints: {len(jobs)}")
    print()
    print("By dataset:")
    for dataset_name, count in sorted(dataset_counts.items()):
        print(f"  {dataset_name}: {count}")

    print()
    print("By dataset / architecture:")
    for (dataset_name, architecture), count in sorted(architecture_counts.items()):
        print(f"  {dataset_name} / {architecture}: {count}")

    print()
    print("Discovered checkpoints:")
    for job in jobs:
        print(
            "  - "
            + str(job["checkpoint_path"].relative_to(MODEL_ROOT))
        )
    print("=" * 76)

    jobs_by_group = {}
    for job in jobs:
        key = (job["dataset_name"], job["architecture"])
        jobs_by_group.setdefault(key, []).append(job)

    total_success = 0
    total_skipped = 0
    total_failed = 0
    failed_models = []

    for dataset_name, architecture in sorted(jobs_by_group):
        group_jobs = jobs_by_group[(dataset_name, architecture)]

        print()
        print("=" * 76)
        print(f"GROUP        : {dataset_name} / {architecture}")
        print(f"Checkpoints  : {len(group_jobs)}")
        print("=" * 76)

        data_loader = None

        try:
            data_loader = build_loader(group_jobs[0])
            actual_batch_size = getattr(data_loader, "batch_size", None)

            print(f"Evaluation split : {group_jobs[0]['split']}")
            print(f"Actual batch     : {actual_batch_size}")
            print(f"Evaluation size  : {len(data_loader.dataset)}")

            for index, job in enumerate(group_jobs, start=1):
                print()
                print(f">>> GROUP MODEL {index}/{len(group_jobs)}")

                result = process_one_model(
                    job=job,
                    data_loader=data_loader,
                )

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
            print()
            print("[ERROR] Could not build/process NLP dataset-architecture group:")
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

    print()
    print("=" * 76)
    print("RQ2 NLP FUNCTION PREDICTION CACHE GENERATION FINISHED")
    print("=" * 76)
    print(f"Total   : {len(jobs)}")
    print(f"Success : {total_success}")
    print(f"Skipped : {total_skipped}")
    print(f"Failed  : {total_failed}")

    if failed_models:
        print()
        print("Failed checkpoints:")
        for path in failed_models:
            print(f"  - {path}")

    print("=" * 76)


if __name__ == "__main__":
    main()
