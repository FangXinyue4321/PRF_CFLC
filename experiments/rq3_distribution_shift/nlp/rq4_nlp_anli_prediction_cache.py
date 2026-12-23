#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ4 NLP - ANLI OOD prediction cache generator

Evaluate the existing MNLI-trained final BERT/ALBERT models on fixed ANLI
R1/R2/R3 test sets. No retraining is performed.

Expected dataset files:
  <input-root>/datasets/anli/test_r1-00000-of-00001.parquet
  <input-root>/datasets/anli/test_r2-00000-of-00001.parquet
  <input-root>/datasets/anli/test_r3-00000-of-00001.parquet

Models (strictly 12 final models):
  <input-root>/saved_models/mnli/
    {bert_base_uncased,albert_base_v2}/
    {aug1,aug2}/model{1,2,3}/final_model/

Outputs:
  <workspace>/saved_predictions/rq4_ood/anli/
    r1/<arch>/<aug>/<model>/final_model_predictions.npz
    r2/<arch>/<aug>/<model>/final_model_predictions.npz
    r3/<arch>/<aug>/<model>/final_model_predictions.npz

Core cache fields:
  probs, predictions, labels, accuracy

Additional fields:
  sample_indices, source_dataset, source_split, anli_round,
  architecture, augmentation, model_id, checkpoint,
  model_path, dataset_path, label_mapping, num_samples

The script is resumable: existing valid caches are skipped.
"""

from __future__ import annotations
from project_paths import legacy_path, input_root, runtime_root

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ANLI_ROOT = Path(legacy_path('datasets/anli'))
MODEL_ROOT = Path(legacy_path('saved_models/mnli'))
OUTPUT_ROOT = Path(legacy_path('saved_predictions/rq4_ood/anli'))

ARCHITECTURES = ("bert_base_uncased", "albert_base_v2")
AUGMENTATIONS = ("aug1", "aug2")
MODEL_IDS = ("model1", "model2", "model3")
CHECKPOINT = "final_model"
ROUNDS = ("r1", "r2", "r3")

DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_LENGTH = 128

SEMANTIC_LABELS = ("contradiction", "neutral", "entailment")

STRING_LABEL_ALIASES = {
    "c": "contradiction",
    "contradiction": "contradiction",
    "n": "neutral",
    "neutral": "neutral",
    "e": "entailment",
    "entailment": "entailment",
}

PREMISE_CANDIDATES = ("premise", "context", "sentence1", "text_a", "text1")
HYPOTHESIS_CANDIDATES = ("hypothesis", "sentence2", "text_b", "text2")
LABEL_CANDIDATES = ("label", "labels", "gold_label", "gold", "target")


def norm_name(x) -> str:
    return str(x).strip().lower().replace("-", "_").replace(" ", "_")


def choose_column(columns, candidates, kind):
    lookup = {norm_name(c): c for c in columns}
    for candidate in candidates:
        if norm_name(candidate) in lookup:
            return lookup[norm_name(candidate)]
    raise ValueError(
        f"Cannot identify ANLI {kind} column. "
        f"Available columns={list(columns)}, accepted={list(candidates)}"
    )


def find_parquet(split: str, round_name: str) -> Path:
    exact = ANLI_ROOT / f"{split}_{round_name}-00000-of-00001.parquet"
    if exact.exists():
        return exact
    matches = sorted(ANLI_ROOT.glob(f"{split}_{round_name}*.parquet"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"No ANLI parquet for split={split}, round={round_name} in {ANLI_ROOT}"
        )
    raise RuntimeError(f"Multiple parquet files matched: {matches}")


def get_model_dir(arch, aug, model_id) -> Path:
    return MODEL_ROOT / arch / aug / model_id / CHECKPOINT


def valid_hf_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "pytorch_model.bin").exists()
        or (path / "model.safetensors").exists()
    )


def get_output_path(round_name, arch, aug, model_id) -> Path:
    return (
        OUTPUT_ROOT / round_name / arch / aug / model_id
        / f"{CHECKPOINT}_predictions.npz"
    )


def raw_labels_to_semantics(series: pd.Series) -> Tuple[List[str], str]:
    if series.isna().any():
        raise ValueError(f"ANLI labels contain {int(series.isna().sum())} NaNs.")

    # Explicit conventional numeric NLI encoding only.
    if pd.api.types.is_numeric_dtype(series):
        values = sorted({int(v) for v in series.tolist()})
        if values != [0, 1, 2]:
            raise ValueError(
                f"Numeric ANLI labels must be exactly 0/1/2; observed {values}."
            )
        mapping = {0: "contradiction", 1: "neutral", 2: "entailment"}
        return [mapping[int(v)] for v in series.tolist()], json.dumps(mapping)

    observed = sorted({str(v) for v in series.tolist()})
    result = []
    mapping = {}
    for raw in series.tolist():
        key = str(raw).strip().lower()
        if key not in STRING_LABEL_ALIASES:
            raise ValueError(
                f"Unknown ANLI label {raw!r}; observed labels={observed}. "
                "Expected c/n/e or contradiction/neutral/entailment."
            )
        semantic = STRING_LABEL_ALIASES[key]
        result.append(semantic)
        mapping[str(raw)] = semantic
    return result, json.dumps(mapping, sort_keys=True)


def load_anli(split: str, round_name: str):
    file_path = find_parquet(split, round_name)
    df = pd.read_parquet(file_path)
    if df.empty:
        raise ValueError(f"Empty ANLI file: {file_path}")

    premise_col = choose_column(df.columns, PREMISE_CANDIDATES, "premise")
    hypothesis_col = choose_column(df.columns, HYPOTHESIS_CANDIDATES, "hypothesis")
    label_col = choose_column(df.columns, LABEL_CANDIDATES, "label")

    if df[premise_col].isna().any() or df[hypothesis_col].isna().any():
        raise ValueError(f"Missing premise/hypothesis text in {file_path}")

    semantics, raw_mapping = raw_labels_to_semantics(df[label_col])
    observed = sorted(set(semantics))
    if observed != sorted(SEMANTIC_LABELS):
        raise ValueError(
            f"Expected all 3 NLI classes in {file_path}; observed {observed}"
        )

    print("\n" + "=" * 78)
    print(f"ANLI {round_name.upper()} / {split}")
    print("=" * 78)
    print(f"file           : {file_path}")
    print(f"rows           : {len(df)}")
    print(f"premise column : {premise_col}")
    print(f"hypothesis col : {hypothesis_col}")
    print(f"label column   : {label_col}")
    print(f"raw labels     : {sorted({str(x) for x in df[label_col].tolist()})}")
    print(f"semantic labels: {observed}")

    return {
        "file_path": file_path,
        "premises": df[premise_col].astype(str).tolist(),
        "hypotheses": df[hypothesis_col].astype(str).tolist(),
        "semantic_labels": semantics,
        "raw_label_mapping": raw_mapping,
        "sample_indices": np.arange(len(df), dtype=np.int64),
    }


def semantic_to_model_ids(model) -> Tuple[Dict[str, int], str]:
    """
    Prefer explicit semantic labels stored in the checkpoint config.
    If the config only exposes generic LABEL_0/LABEL_1/LABEL_2, use the
    standard MNLI sequence-classification order:
      contradiction=0, neutral=1, entailment=2.
    """
    found: Dict[str, int] = {}

    for name, idx in (getattr(model.config, "label2id", None) or {}).items():
        key = str(name).strip().lower()
        if key in STRING_LABEL_ALIASES:
            found[STRING_LABEL_ALIASES[key]] = int(idx)

    for idx, name in (getattr(model.config, "id2label", None) or {}).items():
        key = str(name).strip().lower()
        if key in STRING_LABEL_ALIASES:
            found[STRING_LABEL_ALIASES[key]] = int(idx)

    if set(found) == set(SEMANTIC_LABELS):
        if sorted(found.values()) != [0, 1, 2]:
            raise ValueError(f"Invalid semantic label IDs in model config: {found}")
        return found, "model_config"

    if int(getattr(model.config, "num_labels", 0)) != 3:
        raise ValueError(
            f"Expected 3-class MNLI checkpoint, got "
            f"num_labels={getattr(model.config, 'num_labels', None)}"
        )

    return {
        "contradiction": 0,
        "neutral": 1,
        "entailment": 2,
    }, "standard_mnli_fallback"


class PairDataset(Dataset):
    def __init__(self, premises, hypotheses, labels):
        self.premises = premises
        self.hypotheses = hypotheses
        self.labels = np.asarray(labels, dtype=np.int64)
        if not (
            len(self.premises) == len(self.hypotheses) == len(self.labels)
        ):
            raise ValueError("Dataset lengths do not match.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.premises[idx],
            self.hypotheses[idx],
            int(self.labels[idx]),
            int(idx),
        )


def make_collate(tokenizer, max_length):
    def collate(batch):
        premises = [x[0] for x in batch]
        hypotheses = [x[1] for x in batch]
        labels = torch.tensor([x[2] for x in batch], dtype=torch.long)
        indices = torch.tensor([x[3] for x in batch], dtype=torch.long)

        tokens = tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return tokens, labels, indices
    return collate


@torch.inference_mode()
def infer(model, tokenizer, anli_data, labels, device, batch_size, max_length):
    ds = PairDataset(
        anli_data["premises"],
        anli_data["hypotheses"],
        labels,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate(tokenizer, max_length),
    )

    model.eval()
    all_probs, all_preds, all_labels, all_indices = [], [], [], []

    for tokens, y, indices in loader:
        tokens = {k: v.to(device, non_blocking=True) for k, v in tokens.items()}
        logits = model(**tokens).logits
        if logits.ndim != 2 or logits.shape[1] != 3:
            raise ValueError(f"Expected logits [N,3], got {tuple(logits.shape)}")

        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        all_probs.append(probs.cpu().numpy().astype(np.float32))
        all_preds.append(preds.cpu().numpy().astype(np.int64))
        all_labels.append(y.numpy().astype(np.int64))
        all_indices.append(indices.numpy().astype(np.int64))

    probs = np.concatenate(all_probs)
    preds = np.concatenate(all_preds)
    labels_out = np.concatenate(all_labels)
    indices = np.concatenate(all_indices)

    expected_indices = np.arange(len(ds), dtype=np.int64)
    if not np.array_equal(indices, expected_indices):
        raise RuntimeError("ANLI sample order changed during inference.")
    if not np.array_equal(labels_out, labels):
        raise RuntimeError("ANLI label order changed during inference.")
    if probs.shape != (len(ds), 3):
        raise RuntimeError(f"Unexpected probability shape: {probs.shape}")
    if not np.isfinite(probs).all():
        raise RuntimeError("Non-finite probabilities found.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Probability rows do not sum to 1.")

    return {
        "probs": probs,
        "predictions": preds,
        "labels": labels_out,
        "sample_indices": indices,
        "accuracy": float(np.mean(preds == labels_out)),
    }


def scalar(data, key):
    value = data[key]
    return value.item() if isinstance(value, np.ndarray) and value.shape == () else value


def cache_valid(path, labels, round_name, split):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {"probs", "predictions", "labels", "accuracy", "sample_indices"}
            if not required.issubset(data.files):
                return False

            n = len(labels)
            if np.asarray(data["probs"]).shape != (n, 3):
                return False
            if np.asarray(data["predictions"]).shape != (n,):
                return False
            if not np.array_equal(np.asarray(data["labels"]), labels):
                return False
            if not np.array_equal(
                np.asarray(data["sample_indices"]),
                np.arange(n, dtype=np.int64),
            ):
                return False
            if "anli_round" in data.files and str(scalar(data, "anli_round")) != round_name:
                return False
            if "source_split" in data.files and str(scalar(data, "source_split")) != split:
                return False
        return True
    except Exception:
        return False


def save_result(
    out_path,
    result,
    anli_data,
    split,
    round_name,
    arch,
    aug,
    model_id,
    model_path,
    label_mapping,
    mapping_source,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Strings are fixed-width Unicode arrays, keeping allow_pickle=False safe.
    np.savez_compressed(
        out_path,
        probs=result["probs"],
        predictions=result["predictions"],
        labels=result["labels"],
        accuracy=np.asarray(result["accuracy"], dtype=np.float64),
        sample_indices=result["sample_indices"],
        source_dataset=np.asarray("anli"),
        source_split=np.asarray(split),
        anli_round=np.asarray(round_name),
        architecture=np.asarray(arch),
        augmentation=np.asarray(aug),
        model_id=np.asarray(model_id),
        checkpoint=np.asarray(CHECKPOINT),
        model_path=np.asarray(str(model_path)),
        dataset_path=np.asarray(str(anli_data["file_path"])),
        label_mapping=np.asarray(json.dumps(label_mapping, sort_keys=True)),
        label_mapping_source=np.asarray(mapping_source),
        raw_label_mapping=np.asarray(anli_data["raw_label_mapping"]),
        num_samples=np.asarray(len(result["labels"]), dtype=np.int64),
    )


def evaluate_job(
    anli_data,
    split,
    round_name,
    arch,
    aug,
    model_id,
    device,
    batch_size,
    max_length,
    overwrite,
):
    mdir = get_model_dir(arch, aug, model_id)
    if not valid_hf_dir(mdir):
        raise FileNotFoundError(f"Missing/invalid HF checkpoint: {mdir}")

    tokenizer = AutoTokenizer.from_pretrained(
        mdir,
        local_files_only=True,
        use_fast=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        mdir,
        local_files_only=True,
    )

    label_mapping, mapping_source = semantic_to_model_ids(model)
    labels = np.asarray(
        [label_mapping[x] for x in anli_data["semantic_labels"]],
        dtype=np.int64,
    )

    out_path = get_output_path(round_name, arch, aug, model_id)

    if not overwrite and cache_valid(out_path, labels, round_name, split):
        print(
            f"SKIP: {round_name} | {arch} | {aug} | {model_id} "
            f"(valid cache exists)"
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return "skipped"

    print("\n" + "-" * 78)
    print(f"round          : {round_name}")
    print(f"architecture   : {arch}")
    print(f"augmentation   : {aug}")
    print(f"model_id       : {model_id}")
    print(f"checkpoint     : {CHECKPOINT}")
    print(f"model path     : {mdir}")
    print(f"output         : {out_path}")
    print(f"samples        : {len(labels)}")
    print(f"label mapping  : {label_mapping}")
    print(f"mapping source : {mapping_source}")
    print("-" * 78)

    model.to(device)
    result = infer(
        model, tokenizer, anli_data, labels,
        device, batch_size, max_length,
    )

    save_result(
        out_path,
        result,
        anli_data,
        split,
        round_name,
        arch,
        aug,
        model_id,
        mdir,
        label_mapping,
        mapping_source,
    )

    print(f"accuracy       : {result['accuracy']:.6f}")
    print(f"SAVED          : {out_path}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return "saved"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("test", "dev"), default="test")
    p.add_argument("--rounds", nargs="+", choices=ROUNDS, default=list(ROUNDS))
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.max_length <= 0:
        raise ValueError("--max-length must be > 0")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    print("=" * 78)
    print("RQ4 NLP - ANLI OOD PREDICTION CACHE")
    print("=" * 78)
    print(f"ANLI root      : {ANLI_ROOT}")
    print(f"model root     : {MODEL_ROOT}")
    print(f"output root    : {OUTPUT_ROOT}")
    print(f"split          : {args.split}")
    print(f"rounds         : {args.rounds}")
    print(f"architectures  : {ARCHITECTURES}")
    print(f"augmentations  : {AUGMENTATIONS}")
    print(f"model IDs      : {MODEL_IDS}")
    print(f"checkpoint     : {CHECKPOINT}")
    print(f"batch size     : {args.batch_size}")
    print(f"max length     : {args.max_length}")
    print(f"device         : {device}")
    print(f"overwrite      : {args.overwrite}")

    # Fixed datasets: each round is read once and reused for all 12 models.
    datasets = {r: load_anli(args.split, r) for r in args.rounds}

    # Strict enumeration: no recursive scan, therefore no epoch_3, best_model,
    # snapshots, or label-corrupt directories can enter this experiment.
    jobs = []
    for arch in ARCHITECTURES:
        for aug in AUGMENTATIONS:
            for model_id in MODEL_IDS:
                mdir = get_model_dir(arch, aug, model_id)
                if not valid_hf_dir(mdir):
                    raise FileNotFoundError(
                        f"Expected final model is missing/invalid: {mdir}"
                    )
                jobs.append((arch, aug, model_id))

    if len(jobs) != 12:
        raise RuntimeError(f"Expected exactly 12 final models, got {len(jobs)}")

    total = len(jobs) * len(datasets)
    print(f"\nvalidated final models : {len(jobs)}")
    print(f"total evaluations      : {total}")

    saved = skipped = failed = 0
    failures = []
    counter = 0

    for round_name, anli_data in datasets.items():
        for arch, aug, model_id in jobs:
            counter += 1
            print(
                f"\n>>> JOB {counter}/{total}: "
                f"{round_name} / {arch} / {aug} / {model_id}"
            )
            try:
                status = evaluate_job(
                    anli_data=anli_data,
                    split=args.split,
                    round_name=round_name,
                    arch=arch,
                    aug=aug,
                    model_id=model_id,
                    device=device,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                    overwrite=args.overwrite,
                )
                if status == "saved":
                    saved += 1
                else:
                    skipped += 1
            except Exception as exc:
                failed += 1
                failures.append(
                    (round_name, arch, aug, model_id, repr(exc))
                )
                print(f"FAILED: {exc}")

    print("\n" + "=" * 78)
    print("DONE")
    print("=" * 78)
    print(f"saved          : {saved}")
    print(f"skipped        : {skipped}")
    print(f"failed         : {failed}")
    print(f"expected total : {total}")
    print(f"output root    : {OUTPUT_ROOT}")

    if failures:
        print("\nFAILURES:")
        for item in failures:
            print(item)
        raise RuntimeError(f"{failed} ANLI evaluations failed.")

    missing = []
    for round_name in datasets:
        for arch, aug, model_id in jobs:
            p = get_output_path(round_name, arch, aug, model_id)
            if not p.exists():
                missing.append(str(p))

    if missing:
        raise RuntimeError(
            "Some expected cache files are missing:\n" + "\n".join(missing)
        )

    print("\nAll expected ANLI caches are present.")
    print("Expected cache count:", total)
    print("Next: compute R1/R2/R3 pairwise functional distances and correlations.")


if __name__ == "__main__":
    main()
