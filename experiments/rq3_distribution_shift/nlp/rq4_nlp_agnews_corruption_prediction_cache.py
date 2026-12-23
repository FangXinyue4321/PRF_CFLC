#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ4 NLP - AG News controlled-corruption prediction cache generator (V3)

IMPORTANT
---------
The 20 fixed corrupted datasets must already exist under:
    <input-root>/datasets/agnews_corruption/

This V3 deliberately DOES NOT rebuild a vocabulary.

Instead, for each fixed corruption condition it:
  1. safely backs up the original AG News test.jsonl;
  2. temporarily stages the fixed corrupted JSONL as test.jsonl;
  3. calls the project's existing datasets.agnews.get_dataloader(...);
  4. restores the original clean test.jsonl immediately after the DataLoader
     has materialized its dataset;
  5. loads models using the project's existing
     models.loader.load_model_from_path(...);
  6. evaluates exactly 12 final models on each of 20 fixed corruption sets.

This makes corruption prediction use the SAME project preprocessing/model
loading pipeline as prediction_cache_nlp_rq2.py.

Expected final models:
  <input-root>/saved_models/agnews/
    {lstm,gru}/{aug1,aug2}/model{1,2,3}/final.pth

Output:
  <workspace>/saved_predictions/rq4_corruption_nlp/agnews/
    <corruption>/severity_<1..5>/<arch>/<aug>/<model>/final_predictions.npz

Total expected caches:
    4 corruptions x 5 severities x 12 models = 240

The script is resumable. Existing valid caches are skipped.

Safety:
- The original clean test.jsonl is restored with try/finally.
- A persistent safety backup is also kept beside it during execution.
- The script refuses to start if a stale safety backup already exists.
"""

from __future__ import annotations
from project_paths import legacy_path, input_root, runtime_root, dataset_root

import argparse
import os
import gc
import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from models.loader import load_model_from_path


if "PRF_PRIVATE_DATASET_ROOT" not in os.environ:
    raise RuntimeError("Use the launcher to stage a private AG News dataset copy.")
DATA_ROOT = Path(dataset_root()) / 'agnews'
CLEAN_TEST = DATA_ROOT / "test.jsonl"
SAFETY_BACKUP = DATA_ROOT / "test.jsonl.rq4_clean_backup"

CORRUPTION_ROOT = Path(legacy_path('datasets/agnews_corruption'))
MODEL_ROOT = Path(legacy_path('saved_models/agnews'))
PRED_ROOT = Path(legacy_path('saved_predictions/rq4_corruption_nlp/agnews'))

ARCHITECTURES = ("lstm", "gru")
AUGMENTATIONS = ("aug1", "aug2")
MODEL_IDS = ("model1", "model2", "model3")
CORRUPTIONS = ("typo", "word_delete", "word_swap", "synonym_replace")
SEVERITIES = (1, 2, 3, 4, 5)

CHECKPOINT_NAME = "final.pth"
CHECKPOINT_STEM = "final"

AGNEWS_BATCH_SIZE = 256
NUM_WORKERS = 4
PIN_MEMORY = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def corruption_file(corruption: str, severity: int) -> Path:
    return (
        CORRUPTION_ROOT
        / corruption
        / f"severity_{severity}"
        / "test.jsonl"
    )


def model_checkpoint(
    architecture: str,
    augmentation: str,
    model_id: str,
) -> Path:
    return (
        MODEL_ROOT
        / architecture
        / augmentation
        / model_id
        / CHECKPOINT_NAME
    )


def output_path(
    corruption: str,
    severity: int,
    architecture: str,
    augmentation: str,
    model_id: str,
) -> Path:
    return (
        PRED_ROOT
        / corruption
        / f"severity_{severity}"
        / architecture
        / augmentation
        / model_id
        / f"{CHECKPOINT_STEM}_predictions.npz"
    )


def validate_fixed_corruption_file(path: Path) -> int:
    if not path.exists():
        raise FileNotFoundError(f"Missing fixed corruption dataset:\n{path}")

    count = 0
    labels = set()

    with path.open("r", encoding="utf-8") as f:
        for expected_index, line in enumerate(f):
            obj = json.loads(line)

            if "text" not in obj or "label" not in obj:
                raise ValueError(
                    f"Corruption JSONL must contain text and label: {path}"
                )

            if "sample_index" in obj:
                if int(obj["sample_index"]) != expected_index:
                    raise ValueError(
                        f"Noncanonical sample_index in {path}: "
                        f"row={expected_index}, "
                        f"sample_index={obj['sample_index']}"
                    )

            labels.add(int(obj["label"]))
            count += 1

    if count != 7600:
        raise ValueError(
            f"Expected 7600 AG News test samples, got {count}: {path}"
        )

    if labels not in ({1, 2, 3, 4}, {0, 1, 2, 3}):
        raise ValueError(
            f"Unexpected label set in {path}: {sorted(labels)}"
        )

    return count


def validate_inputs():
    if not CLEAN_TEST.exists():
        raise FileNotFoundError(f"Clean AG News test file missing:\n{CLEAN_TEST}")

    if SAFETY_BACKUP.exists():
        raise RuntimeError(
            "A stale RQ4 safety backup already exists:\n"
            f"{SAFETY_BACKUP}\n\n"
            "This usually means a previous run was interrupted during dataset "
            "staging. Do NOT delete it blindly. First compare/restore it as "
            "test.jsonl, then rerun this script."
        )

    datasets = {}
    for corruption in CORRUPTIONS:
        for severity in SEVERITIES:
            p = corruption_file(corruption, severity)
            n = validate_fixed_corruption_file(p)
            datasets[(corruption, severity)] = p

    jobs = []
    for architecture in ARCHITECTURES:
        for augmentation in AUGMENTATIONS:
            for model_id in MODEL_IDS:
                ckpt = model_checkpoint(
                    architecture, augmentation, model_id
                )
                if not ckpt.exists():
                    raise FileNotFoundError(
                        f"Missing expected final checkpoint:\n{ckpt}"
                    )
                jobs.append(
                    {
                        "architecture": architecture,
                        "augmentation": augmentation,
                        "model_id": model_id,
                        "checkpoint": ckpt,
                    }
                )

    if len(datasets) != 20:
        raise RuntimeError(f"Expected 20 corruption sets, got {len(datasets)}")
    if len(jobs) != 12:
        raise RuntimeError(f"Expected 12 final models, got {len(jobs)}")

    return datasets, jobs


def stage_corruption_as_project_test(corruption_path: Path):
    """
    Replace clean test.jsonl with a project-loader-compatible JSONL.

    We intentionally write only the clean schema {text, label}; extra RQ4
    metadata is not exposed to the existing AG News loader.
    """
    if SAFETY_BACKUP.exists():
        raise RuntimeError(
            f"Safety backup unexpectedly exists: {SAFETY_BACKUP}"
        )

    # Persistent copy: survives Python exceptions and most process failures.
    shutil.copy2(CLEAN_TEST, SAFETY_BACKUP)

    staged_tmp = DATA_ROOT / "test.jsonl.rq4_staged_tmp"

    try:
        with corruption_path.open("r", encoding="utf-8") as src, \
             staged_tmp.open("w", encoding="utf-8") as dst:
            for line in src:
                obj = json.loads(line)
                record = {
                    "text": str(obj["text"]),
                    "label": int(obj["label"]),
                }
                dst.write(json.dumps(record, ensure_ascii=False) + "\n")

        staged_tmp.replace(CLEAN_TEST)

    except Exception:
        if staged_tmp.exists():
            staged_tmp.unlink()
        if SAFETY_BACKUP.exists():
            shutil.copy2(SAFETY_BACKUP, CLEAN_TEST)
            SAFETY_BACKUP.unlink()
        raise


def restore_clean_test():
    if not SAFETY_BACKUP.exists():
        raise RuntimeError(
            "Cannot restore clean AG News test set because safety backup "
            f"is missing: {SAFETY_BACKUP}"
        )

    restore_tmp = DATA_ROOT / "test.jsonl.rq4_restore_tmp"
    shutil.copy2(SAFETY_BACKUP, restore_tmp)
    restore_tmp.replace(CLEAN_TEST)
    SAFETY_BACKUP.unlink()


def build_project_loader_for_corruption(corruption_path: Path):
    """
    Use the exact same project AG News loader as the successful clean cache.

    The loader is built while the fixed corrupted JSONL is staged as test.jsonl.
    The original clean file is restored immediately afterward.

    This assumes get_dataloader materializes/reads the JSONL when the dataset
    object is constructed, which is the normal behavior of the existing
    project loader used by prediction_cache_nlp_rq2.py.
    """
    from datasets.agnews import get_dataloader

    stage_corruption_as_project_test(corruption_path)

    try:
        loader = get_dataloader(
            split="test",
            shuffle=False,
            batch_size=AGNEWS_BATCH_SIZE,
            num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY,
        )

        dataset_size = len(loader.dataset)
        if dataset_size != 7600:
            raise ValueError(
                f"Project AG News loader returned {dataset_size} samples; "
                "expected 7600."
            )

        return loader

    finally:
        restore_clean_test()


def extract_logits(output):
    if torch.is_tensor(output):
        return output

    if hasattr(output, "logits"):
        return output.logits

    if isinstance(output, Mapping):
        if "logits" not in output:
            raise KeyError("Model output mapping has no 'logits'.")
        return output["logits"]

    if isinstance(output, (tuple, list)):
        if not output:
            raise ValueError("Model returned empty tuple/list.")
        return output[0]

    raise TypeError(f"Unsupported model output type: {type(output)}")


@torch.no_grad()
def predict_model(model, data_loader, device):
    """
    Copied in behavior from the successful clean NLP prediction cache pipeline.
    Expected AG News batch:
        (input_ids, lengths, labels)
    """
    model.eval()

    all_probs = []
    all_labels = []

    for batch in data_loader:
        if not isinstance(batch, (tuple, list)) or len(batch) != 3:
            raise ValueError(
                "Expected project AG News batch "
                "(input_ids, lengths, labels), "
                f"got type={type(batch)}, "
                f"len={len(batch) if isinstance(batch, (tuple, list)) else 'N/A'}"
            )

        input_ids, lengths, label_tensor = batch

        input_ids = input_ids.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)

        batch_labels = (
            label_tensor.detach().cpu().numpy()
            if torch.is_tensor(label_tensor)
            else np.asarray(label_tensor)
        )

        logits = extract_logits(model(input_ids, lengths))

        if not torch.is_tensor(logits):
            raise TypeError("Extracted logits are not a torch.Tensor.")

        if logits.ndim != 2:
            raise ValueError(
                f"Expected classification logits (N,C), got {tuple(logits.shape)}"
            )

        probs = torch.softmax(logits, dim=1)

        all_probs.append(
            probs.detach().cpu().numpy().astype(np.float32)
        )
        all_labels.append(
            np.asarray(batch_labels).reshape(-1)
        )

    if not all_probs:
        raise RuntimeError("AG News DataLoader produced no batches.")

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0).astype(np.int64)
    predictions = np.argmax(probs, axis=1).astype(np.int64)

    if probs.shape[0] != 7600:
        raise ValueError(
            f"Expected 7600 predictions, got {probs.shape[0]}"
        )

    if predictions.shape != labels.shape:
        raise ValueError(
            f"Prediction/label shape mismatch: "
            f"{predictions.shape} vs {labels.shape}"
        )

    return probs, predictions, labels


def compute_accuracy(predictions, labels):
    return float(np.mean(predictions == labels))


def cache_valid(path: Path, expected_n: int = 7600) -> bool:
    if not path.exists():
        return False

    try:
        with np.load(path, allow_pickle=False) as data:
            required = {
                "probs",
                "predictions",
                "labels",
                "accuracy",
                "sample_indices",
                "corruption",
                "severity",
            }

            if not required.issubset(data.files):
                return False

            probs = np.asarray(data["probs"])
            predictions = np.asarray(data["predictions"])
            labels = np.asarray(data["labels"])
            sample_indices = np.asarray(data["sample_indices"])

            if probs.ndim != 2 or probs.shape[0] != expected_n:
                return False
            if predictions.shape != (expected_n,):
                return False
            if labels.shape != (expected_n,):
                return False
            if not np.array_equal(
                sample_indices,
                np.arange(expected_n, dtype=np.int64),
            ):
                return False
            if not np.isfinite(probs).all():
                return False

        return True

    except Exception:
        return False


def save_prediction_cache(
    output,
    probs,
    predictions,
    labels,
    accuracy,
    corruption,
    severity,
    job,
    corruption_path,
):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.parent / f"{output.stem}.tmp.npz"

    np.savez_compressed(
        temp,
        probs=probs,
        predictions=predictions,
        labels=labels,
        accuracy=np.float32(accuracy),
        sample_indices=np.arange(len(labels), dtype=np.int64),
        dataset=np.asarray("agnews"),
        source_split=np.asarray("test"),
        corruption=np.asarray(corruption),
        severity=np.int32(severity),
        architecture=np.asarray(job["architecture"]),
        augmentation=np.asarray(job["augmentation"]),
        model_id=np.asarray(job["model_id"]),
        checkpoint=np.asarray(CHECKPOINT_STEM),
        model_path=np.asarray(str(job["checkpoint"])),
        corruption_dataset_path=np.asarray(str(corruption_path)),
        preprocessing=np.asarray(
            "Project AG News tokenizer/vocabulary; max_length=128; "
            "deterministic test loader; same pipeline as "
            "prediction_cache_nlp_rq2.py"
        ),
        batch_size=np.int32(AGNEWS_BATCH_SIZE),
        num_samples=np.int32(len(labels)),
    )

    temp.replace(output)


def evaluate_condition(
    corruption,
    severity,
    corruption_path,
    jobs,
    overwrite=False,
):
    print()
    print("=" * 80)
    print(
        f"CONDITION: {corruption} / severity_{severity}"
    )
    print(f"Dataset  : {corruption_path}")
    print("=" * 80)

    # If all 12 caches already exist and are valid, avoid even rebuilding loader.
    pending = []
    for job in jobs:
        out = output_path(
            corruption,
            severity,
            job["architecture"],
            job["augmentation"],
            job["model_id"],
        )
        if not overwrite and cache_valid(out):
            print(
                "[SKIP] "
                f"{job['architecture']}/{job['augmentation']}/"
                f"{job['model_id']} (valid cache)"
            )
        else:
            pending.append(job)

    if not pending:
        print("All 12 caches already valid for this condition.")
        return 0, 12, 0, []

    print("[1/2] Building project AG News DataLoader from fixed corrupted text...")
    loader = build_project_loader_for_corruption(corruption_path)
    print(f"      Evaluation size : {len(loader.dataset)}")
    print(f"      Batch size      : {getattr(loader, 'batch_size', None)}")
    print("      Clean test.jsonl restored after loader construction.")

    saved = 0
    skipped = 12 - len(pending)
    failed = 0
    failures = []

    for index, job in enumerate(pending, start=1):
        architecture = job["architecture"]
        augmentation = job["augmentation"]
        model_id = job["model_id"]
        checkpoint = job["checkpoint"]

        out = output_path(
            corruption,
            severity,
            architecture,
            augmentation,
            model_id,
        )

        print()
        print(
            f">>> MODEL {index}/{len(pending)}: "
            f"{architecture} / {augmentation} / {model_id}"
        )
        print(f"checkpoint : {checkpoint}")
        print(f"output     : {out}")

        model = None

        try:
            print("    Loading model with project models.loader...")
            model = load_model_from_path(
                dataset_name="agnews",
                architecture=architecture,
                checkpoint_path=str(checkpoint),
                device=DEVICE,
            )

            print("    Running prediction...")
            probs, predictions, labels = predict_model(
                model=model,
                data_loader=loader,
                device=DEVICE,
            )

            accuracy = compute_accuracy(predictions, labels)

            save_prediction_cache(
                output=out,
                probs=probs,
                predictions=predictions,
                labels=labels,
                accuracy=accuracy,
                corruption=corruption,
                severity=severity,
                job=job,
                corruption_path=corruption_path,
            )

            print(f"    accuracy : {accuracy:.6f}")
            print(f"    SAVED    : {out}")
            saved += 1

        except Exception as exc:
            failed += 1
            failures.append(
                (
                    corruption,
                    severity,
                    architecture,
                    augmentation,
                    model_id,
                    f"{type(exc).__name__}: {exc}",
                )
            )
            print(
                f"    FAILED   : {type(exc).__name__}: {exc}"
            )

        finally:
            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    del loader
    gc.collect()

    return saved, skipped, failed, failures


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overwrite-predictions",
        action="store_true",
        help="Recompute prediction caches even if a valid cache already exists.",
    )
    parser.add_argument(
        "--only-corruption",
        choices=CORRUPTIONS,
        default=None,
        help="Optional: run only one corruption type.",
    )
    parser.add_argument(
        "--only-severity",
        type=int,
        choices=SEVERITIES,
        default=None,
        help="Optional: run only one severity.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print()
    print("=" * 80)
    print("RQ4 NLP - AG NEWS CORRUPTION PREDICTION CACHE V3")
    print("=" * 80)
    print(f"Clean test       : {CLEAN_TEST}")
    print(f"Corruption root  : {CORRUPTION_ROOT}")
    print(f"Prediction root  : {PRED_ROOT}")
    print(f"Model root       : {MODEL_ROOT}")
    print(f"Device           : {DEVICE}")
    print(f"Batch size       : {AGNEWS_BATCH_SIZE}")
    print(f"Overwrite        : {args.overwrite_predictions}")

    datasets, jobs = validate_inputs()

    selected_conditions = []
    for (corruption, severity), path in datasets.items():
        if args.only_corruption and corruption != args.only_corruption:
            continue
        if args.only_severity and severity != args.only_severity:
            continue
        selected_conditions.append((corruption, severity, path))

    expected = len(selected_conditions) * len(jobs)

    print()
    print(f"Fixed datasets   : {len(datasets)} (expected 20)")
    print(f"Final models     : {len(jobs)} (expected 12)")
    print(f"Selected conds   : {len(selected_conditions)}")
    print(f"Prediction jobs  : {expected}")

    total_saved = 0
    total_skipped = 0
    total_failed = 0
    failures = []

    try:
        for cond_index, (
            corruption,
            severity,
            corruption_path,
        ) in enumerate(selected_conditions, start=1):

            print()
            print(
                f"######## CONDITION {cond_index}/"
                f"{len(selected_conditions)} ########"
            )

            saved, skipped, failed, cond_failures = evaluate_condition(
                corruption=corruption,
                severity=severity,
                corruption_path=corruption_path,
                jobs=jobs,
                overwrite=args.overwrite_predictions,
            )

            total_saved += saved
            total_skipped += skipped
            total_failed += failed
            failures.extend(cond_failures)

    finally:
        # Last-resort restoration if anything outside the normal staging
        # try/finally unexpectedly interrupted a condition.
        if SAFETY_BACKUP.exists():
            print()
            print("[SAFETY] Restoring original clean AG News test.jsonl...")
            restore_clean_test()
            print("[SAFETY] Clean test.jsonl restored.")

    print()
    print("=" * 80)
    print("RQ4 AG NEWS CORRUPTION PREDICTION FINISHED")
    print("=" * 80)
    print(f"Expected : {expected}")
    print(f"Saved    : {total_saved}")
    print(f"Skipped  : {total_skipped}")
    print(f"Failed   : {total_failed}")
    print(f"Root     : {PRED_ROOT}")

    if failures:
        print()
        print("FAILURES:")
        for failure in failures:
            print("  -", failure)
        raise RuntimeError(
            f"{total_failed} prediction jobs failed."
        )

    if total_saved + total_skipped != expected:
        raise RuntimeError(
            "Saved + skipped does not equal expected job count."
        )

    print()
    print("All selected prediction caches are present.")
    print("The original clean AG News test.jsonl has been restored.")


if __name__ == "__main__":
    main()
