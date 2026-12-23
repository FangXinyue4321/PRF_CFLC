#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ4 NLP - MNLI controlled-corruption dataset + prediction cache generator

Purpose
-------
Prepare all MNLI controlled-corruption inputs and prediction caches first;
analysis is intentionally left for a later stage.

Experimental design
-------------------
Clean evaluation split:
    MNLI validation_matched

Architectures:
    bert_base_uncased -> architecture="bert"
    albert_base_v2    -> architecture="albert"

Final models only:
    {bert_base_uncased, albert_base_v2}
    x {aug1, aug2}
    x {model1, model2, model3}
    x final_model
    = 12 models

Corruptions:
    typo
    word_delete
    word_swap
    synonym_replace

Severity targets:
    1 -> 0.05
    2 -> 0.10
    3 -> 0.15
    4 -> 0.20
    5 -> 0.25

Each MNLI example contains premise + hypothesis. Corruption is applied
deterministically to BOTH fields, with independent stable per-field seeds.
The same frozen corrupted examples are therefore evaluated by every model.

Stages
------
--stage generate
    Generate/reuse the 20 fixed corrupted validation_matched datasets only.

--stage regenerate-synonym
    Overwrite ONLY synonym_replace severity 1..5 using V2 all-word severity
    semantics. Other corruption datasets are preserved.

--stage predict
    Use already frozen corruption datasets and create prediction caches.

--stage all
    Generate/reuse datasets, then predict.

Fixed corruption data
---------------------
<workspace>/generated_datasets/mnli_corruption/
    typo/severity_1/validation_matched.jsonl
    ...
    synonym_replace/severity_5/validation_matched.jsonl
    manifest.json

Prediction output
-----------------
<workspace>/saved_predictions/rq4_corruption_nlp/mnli/
    <corruption>/severity_<s>/
        <architecture_folder>/<augmentation>/<model_id>/
            final_model_predictions.npz

Important methodological choices
--------------------------------
1. No model-specific corruption generation.
2. Fixed global seed.
3. Fixed row order and sample_index.
4. Labels are never modified.
5. Synonym severity is defined against ALL ordinary word tokens, not only
   synonym-covered tokens. If the offline lexicon cannot satisfy the target,
   realized_rate is allowed to saturate below target.
6. Prediction uses the project's existing MNLI loader and model loader, not
   a separately reconstructed tokenizer/model implementation.
7. Clean raw rows are read directly through the project's MNLIDataset,
   whose authoritative source is the local validation_matched parquet.
   The original parquet is never overwritten. Frozen premise/hypothesis
   rows are tokenized with the exact local BERT/ALBERT final-model
   tokenizers used by the clean prediction pipeline.
"""

from __future__ import annotations
from project_paths import legacy_path, input_root, runtime_root

import argparse
import gc
import hashlib
import json
import math
import random
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from models.loader import load_model_from_path


# ============================================================================
# Paths / experiment constants
# ============================================================================

DATA_ROOT = Path(legacy_path('datasets'))
MNLI_ROOT = DATA_ROOT / "mnli"
CORRUPTION_ROOT = Path(legacy_path("generated_datasets/mnli_corruption"))

MODEL_ROOT = Path(legacy_path('saved_models/mnli'))
PRED_ROOT = Path(legacy_path('saved_predictions/rq4_corruption_nlp/mnli'))

GLOBAL_SEED = 20260930

CORRUPTIONS = (
    "typo",
    "word_delete",
    "word_swap",
    "synonym_replace",
)

SEVERITY_RATES = {
    1: 0.05,
    2: 0.10,
    3: 0.15,
    4: 0.20,
    5: 0.25,
}

MODEL_SPECS = (
    {
        "folder": "bert_base_uncased",
        "architecture": "bert",
        "tokenizer_path": (
            MODEL_ROOT
            / "bert_base_uncased"
            / "aug1"
            / "model1"
            / "final_model"
        ),
    },
    {
        "folder": "albert_base_v2",
        "architecture": "albert",
        "tokenizer_path": (
            MODEL_ROOT
            / "albert_base_v2"
            / "aug1"
            / "model1"
            / "final_model"
        ),
    },
)

AUGMENTATIONS = ("aug1", "aug2")
MODEL_IDS = ("model1", "model2", "model3")

BATCH_SIZE = 64
NUM_WORKERS = 4
PIN_MEMORY = True
MAX_LENGTH = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# Tokenization for corruption generation only
# ============================================================================

TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)?|[^\w\s]",
    re.UNICODE,
)
WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")


def tokenize_for_corruption(text: str):
    return TOKEN_RE.findall(str(text))


def detokenize(tokens):
    """
    Lightweight deterministic detokenizer for corruption data.
    It keeps punctuation readable and stable. Model tokenization later uses
    the actual BERT/ALBERT tokenizer, so exact whitespace is not semantically
    important as long as text content/order is fixed.
    """
    if not tokens:
        return ""

    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)
    text = re.sub(r"\s+'", "'", text)
    return text.strip()


def ordinary_word_indices(tokens):
    return [
        i for i, token in enumerate(tokens)
        if WORD_RE.match(token)
    ]


def preserve_case(source: str, replacement: str):
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def stable_seed(corruption, severity, sample_index, field):
    raw = (
        f"{GLOBAL_SEED}|{corruption}|{severity}|"
        f"{sample_index}|{field}"
    ).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def target_count(n_words, rate):
    if n_words <= 0:
        return 0
    return max(1, int(round(n_words * rate)))


# Fixed offline lexicon. No internet/WordNet dependency.
SYNONYMS = {
    "good": ["positive", "fine"],
    "bad": ["poor", "negative"],
    "big": ["large", "major"],
    "small": ["little", "minor"],
    "large": ["big", "substantial"],
    "little": ["small"],
    "new": ["recent"],
    "old": ["previous", "former"],
    "young": ["youthful"],
    "important": ["significant"],
    "significant": ["important", "notable"],
    "major": ["significant", "large"],
    "minor": ["small", "lesser"],
    "strong": ["powerful"],
    "weak": ["fragile"],
    "high": ["elevated"],
    "low": ["reduced"],
    "fast": ["quick"],
    "quick": ["fast"],
    "slow": ["gradual"],
    "hard": ["difficult"],
    "difficult": ["hard"],
    "easy": ["simple"],
    "simple": ["easy"],
    "right": ["correct"],
    "correct": ["right"],
    "wrong": ["incorrect"],
    "true": ["accurate"],
    "false": ["incorrect"],
    "possible": ["feasible"],
    "likely": ["probable"],
    "unlikely": ["improbable"],
    "clear": ["obvious"],
    "obvious": ["clear"],
    "different": ["distinct"],
    "similar": ["comparable"],
    "same": ["identical"],
    "many": ["numerous"],
    "few": ["several"],
    "several": ["multiple"],
    "some": ["several"],
    "people": ["persons"],
    "person": ["individual"],
    "man": ["male"],
    "woman": ["female"],
    "child": ["kid"],
    "children": ["kids"],
    "house": ["home"],
    "home": ["house"],
    "car": ["vehicle"],
    "cars": ["vehicles"],
    "road": ["street"],
    "street": ["road"],
    "job": ["work"],
    "work": ["labor"],
    "company": ["firm"],
    "companies": ["firms"],
    "business": ["company"],
    "group": ["team"],
    "groups": ["teams"],
    "team": ["group"],
    "city": ["town"],
    "town": ["city"],
    "country": ["nation"],
    "countries": ["nations"],
    "world": ["globe"],
    "government": ["administration"],
    "official": ["representative"],
    "officials": ["representatives"],
    "police": ["officers"],
    "school": ["academy"],
    "student": ["pupil"],
    "students": ["pupils"],
    "teacher": ["instructor"],
    "teachers": ["instructors"],
    "doctor": ["physician"],
    "doctors": ["physicians"],
    "hospital": ["clinic"],
    "money": ["funds"],
    "price": ["cost"],
    "prices": ["costs"],
    "problem": ["issue"],
    "problems": ["issues"],
    "issue": ["matter"],
    "issues": ["matters"],
    "idea": ["concept"],
    "ideas": ["concepts"],
    "result": ["outcome"],
    "results": ["outcomes"],
    "change": ["alteration"],
    "changes": ["alterations"],
    "reason": ["cause"],
    "reasons": ["causes"],
    "way": ["method"],
    "ways": ["methods"],
    "place": ["location"],
    "places": ["locations"],
    "part": ["portion"],
    "parts": ["portions"],
    "start": ["begin"],
    "started": ["began"],
    "starting": ["beginning"],
    "begin": ["start"],
    "end": ["finish"],
    "ended": ["finished"],
    "finish": ["end"],
    "make": ["create"],
    "made": ["created"],
    "build": ["construct"],
    "built": ["constructed"],
    "use": ["utilize"],
    "used": ["utilized"],
    "show": ["display"],
    "shows": ["displays"],
    "shown": ["displayed"],
    "say": ["state"],
    "said": ["stated"],
    "tell": ["inform"],
    "told": ["informed"],
    "ask": ["request"],
    "asked": ["requested"],
    "help": ["assist"],
    "helps": ["assists"],
    "need": ["require"],
    "needs": ["requires"],
    "want": ["desire"],
    "wants": ["desires"],
    "look": ["view"],
    "looks": ["appears"],
    "see": ["observe"],
    "saw": ["observed"],
    "find": ["discover"],
    "found": ["discovered"],
    "give": ["provide"],
    "gave": ["provided"],
    "get": ["obtain"],
    "got": ["obtained"],
    "take": ["receive"],
    "took": ["received"],
    "move": ["shift"],
    "moved": ["shifted"],
    "go": ["travel"],
    "went": ["traveled"],
    "come": ["arrive"],
    "came": ["arrived"],
    "leave": ["depart"],
    "left": ["departed"],
    "buy": ["purchase"],
    "bought": ["purchased"],
    "sell": ["market"],
    "sold": ["marketed"],
    "win": ["succeed"],
    "won": ["succeeded"],
    "lose": ["fail"],
    "lost": ["failed"],
    "increase": ["rise"],
    "increased": ["rose"],
    "decrease": ["decline"],
    "decreased": ["declined"],
    "rise": ["increase"],
    "fall": ["decline"],
    "close": ["shut"],
    "closed": ["shut"],
    "open": ["unseal"],
    "attack": ["assault"],
    "attacked": ["assaulted"],
    "kill": ["slay"],
    "killed": ["slain"],
    "meet": ["gather"],
    "met": ["gathered"],
    "talk": ["speak"],
    "talked": ["spoke"],
    "speak": ["talk"],
    "live": ["reside"],
    "lived": ["resided"],
    "love": ["adore"],
    "like": ["enjoy"],
    "happy": ["glad"],
    "sad": ["unhappy"],
    "angry": ["mad"],
    "beautiful": ["attractive"],
    "famous": ["well-known"],
    "popular": ["well-liked"],
    "common": ["usual"],
    "usual": ["common"],
    "rare": ["uncommon"],
    "real": ["actual"],
    "main": ["primary"],
    "primary": ["main"],
    "public": ["civic"],
    "private": ["personal"],
    "local": ["regional"],
    "international": ["global"],
    "national": ["countrywide"],
    "available": ["accessible"],
    "full": ["complete"],
    "complete": ["full"],
    "empty": ["vacant"],
    "near": ["close"],
    "far": ["distant"],
    "inside": ["within"],
    "outside": ["external"],
    "before": ["prior"],
    "after": ["following"],
    "during": ["throughout"],
}


def corrupt_typo(tokens, rate, rng):
    out = list(tokens)
    eligible = ordinary_word_indices(out)
    k = min(target_count(len(eligible), rate), len(eligible))
    chosen = rng.sample(eligible, k) if k else []
    changed = 0

    for i in chosen:
        word = out[i]
        if len(word) >= 4:
            j = rng.randrange(0, len(word) - 1)
            chars = list(word)
            chars[j], chars[j + 1] = chars[j + 1], chars[j]
            new_word = "".join(chars)
        elif len(word) >= 2:
            j = rng.randrange(len(word))
            new_word = word[:j] + word[j + 1:]
        else:
            new_word = word

        if new_word and new_word != word:
            out[i] = new_word
            changed += 1

    return out, changed, len(eligible), 0


def corrupt_word_delete(tokens, rate, rng):
    eligible = ordinary_word_indices(tokens)
    k = min(target_count(len(eligible), rate), len(eligible))
    chosen = set(rng.sample(eligible, k)) if k else set()
    out = [
        token for i, token in enumerate(tokens)
        if i not in chosen
    ]
    return out, len(chosen), len(eligible), 0


def corrupt_word_swap(tokens, rate, rng):
    out = list(tokens)
    words = ordinary_word_indices(out)
    n_words = len(words)

    if n_words < 2:
        return out, 0, n_words, 0

    target_positions = min(
        target_count(n_words, rate),
        n_words,
    )

    # Build adjacent word-token pairs in textual word order.
    candidate_pairs = [
        (words[j], words[j + 1])
        for j in range(len(words) - 1)
    ]
    rng.shuffle(candidate_pairs)

    used = set()
    changed_positions = 0

    for a, b in candidate_pairs:
        if a in used or b in used:
            continue

        out[a], out[b] = out[b], out[a]
        used.add(a)
        used.add(b)
        changed_positions += 2

        if changed_positions >= target_positions:
            break

    return out, changed_positions, n_words, 0


def corrupt_synonym(tokens, rate, rng):
    out = list(tokens)
    all_words = ordinary_word_indices(out)
    candidates = [
        i for i in all_words
        if out[i].lower() in SYNONYMS
    ]

    if not all_words or not candidates:
        return out, 0, len(all_words), len(candidates)

    target = target_count(len(all_words), rate)
    k = min(target, len(candidates))
    chosen = rng.sample(candidates, k)

    changed = 0
    for i in chosen:
        source = out[i]
        replacement = rng.choice(SYNONYMS[source.lower()])
        replacement = preserve_case(source, replacement)

        if replacement != source:
            out[i] = replacement
            changed += 1

    return out, changed, len(all_words), len(candidates)


CORRUPT_FUNCS = {
    "typo": corrupt_typo,
    "word_delete": corrupt_word_delete,
    "word_swap": corrupt_word_swap,
    "synonym_replace": corrupt_synonym,
}


# ============================================================================
# Read clean MNLI through the project's existing dataset loader/dataset object
# ============================================================================

def scalar_int(value):
    if torch.is_tensor(value):
        return int(value.detach().cpu().item())
    if isinstance(value, np.ndarray):
        return int(np.asarray(value).item())
    return int(value)


def discover_raw_mnli_rows():
    """
    Read the exact clean MNLI validation_matched rows through the project's
    existing MNLIDataset implementation.

    datasets/mnli.py defines:
        DATA_DIR = Path(DATASET_ROOT) / "mnli"
        validation_matched ->
            validation_matched-00000-of-00001.parquet

    MNLIDataset materializes the raw columns as:
        dataset.premises
        dataset.hypotheses
        dataset.labels

    This is therefore the authoritative source used by the project itself;
    no filename guessing or reconstructed dataset is needed.
    """
    from datasets.mnli import MNLIDataset

    dataset = MNLIDataset(
        split="validation_matched",
    )

    n = len(dataset)

    if not (
        len(dataset.premises) == n
        and len(dataset.hypotheses) == n
        and len(dataset.labels) == n
    ):
        raise RuntimeError(
            "Project MNLIDataset raw-field lengths are inconsistent."
        )

    rows = []
    for i in range(n):
        rows.append(
            {
                "sample_index": i,
                "premise": str(dataset.premises[i]),
                "hypothesis": str(dataset.hypotheses[i]),
                "label": int(dataset.labels[i]),
            }
        )

    source_path = (
        MNLI_ROOT
        / "validation_matched-00000-of-00001.parquet"
    )

    if not source_path.exists():
        raise FileNotFoundError(
            "Project MNLIDataset loaded successfully, but the expected "
            "authoritative parquet path is missing:\n"
            f"{source_path}"
        )

    return rows, f"project_MNLIDataset:{source_path}"

def normalize_label(value):
    if isinstance(value, str):
        v = value.strip().lower()
        mapping = {
            "contradiction": 0,
            "neutral": 1,
            "entailment": 2,
        }
        if v in mapping:
            return mapping[v]
        return int(v)
    return scalar_int(value)


def read_raw_mnli_file(path: Path):
    rows = []

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            raw = [json.loads(line) for line in f if line.strip()]
    else:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            raw = obj
        elif isinstance(obj, Mapping):
            raw = next(
                (
                    obj[k]
                    for k in ("data", "validation_matched", "examples")
                    if k in obj and isinstance(obj[k], list)
                ),
                None,
            )
            if raw is None:
                raise ValueError("Unsupported JSON structure")
        else:
            raise ValueError("Unsupported JSON structure")

    for i, rec in enumerate(raw):
        if not isinstance(rec, Mapping):
            raise ValueError("MNLI row is not a mapping")

        pkey = next(
            (k for k in ("premise", "sentence1") if k in rec),
            None,
        )
        hkey = next(
            (k for k in ("hypothesis", "sentence2") if k in rec),
            None,
        )
        lkey = next(
            (k for k in ("label", "labels", "gold_label") if k in rec),
            None,
        )

        if not (pkey and hkey and lkey):
            raise ValueError("Missing premise/hypothesis/label keys")

        rows.append(
            {
                "sample_index": i,
                "premise": str(rec[pkey]),
                "hypothesis": str(rec[hkey]),
                "label": normalize_label(rec[lkey]),
            }
        )

    return rows


# ============================================================================
# Fixed corruption dataset generation
# ============================================================================

def corruption_file(corruption, severity):
    return (
        CORRUPTION_ROOT
        / corruption
        / f"severity_{severity}"
        / "validation_matched.jsonl"
    )


def corrupt_field(
    text,
    corruption,
    severity,
    sample_index,
    field_name,
):
    tokens = tokenize_for_corruption(text)
    rng = random.Random(
        stable_seed(corruption, severity, sample_index, field_name)
    )
    new_tokens, changed, denominator, synonym_available = (
        CORRUPT_FUNCS[corruption](
            tokens,
            SEVERITY_RATES[severity],
            rng,
        )
    )
    return {
        "text": detokenize(new_tokens),
        "changed": int(changed),
        "denominator": int(denominator),
        "synonym_available": int(synonym_available),
    }


def generate_one_corruption(
    clean_rows,
    corruption,
    severity,
    overwrite=False,
):
    out = corruption_file(corruption, severity)
    rate = SEVERITY_RATES[severity]

    if out.exists() and not overwrite:
        stats = validate_and_measure_corruption(out, clean_rows)
        print_stats("REUSE", corruption, severity, rate, stats)
        return out, stats

    out.parent.mkdir(parents=True, exist_ok=True)

    total_changed = 0
    total_words = 0
    synonym_available = 0
    changed_samples = 0
    changed_premises = 0
    changed_hypotheses = 0

    with out.open("w", encoding="utf-8") as f:
        for row in clean_rows:
            idx = row["sample_index"]

            p = corrupt_field(
                row["premise"],
                corruption,
                severity,
                idx,
                "premise",
            )
            h = corrupt_field(
                row["hypothesis"],
                corruption,
                severity,
                idx,
                "hypothesis",
            )

            total_changed += p["changed"] + h["changed"]
            total_words += p["denominator"] + h["denominator"]
            synonym_available += (
                p["synonym_available"] + h["synonym_available"]
            )

            premise_changed = p["text"] != row["premise"]
            hypothesis_changed = h["text"] != row["hypothesis"]

            changed_premises += int(premise_changed)
            changed_hypotheses += int(hypothesis_changed)
            changed_samples += int(premise_changed or hypothesis_changed)

            rec = {
                "sample_index": idx,
                "label": int(row["label"]),
                "premise": p["text"],
                "hypothesis": h["text"],
                "source_premise": row["premise"],
                "source_hypothesis": row["hypothesis"],
                "corruption": corruption,
                "severity": int(severity),
                "target_rate": float(rate),
                "premise_num_changed": p["changed"],
                "hypothesis_num_changed": h["changed"],
                "premise_num_words": p["denominator"],
                "hypothesis_num_words": h["denominator"],
                "premise_synonym_available": p["synonym_available"],
                "hypothesis_synonym_available": h["synonym_available"],
                "generator_version": 2,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "rows": len(clean_rows),
        "changed_samples": changed_samples,
        "changed_premises": changed_premises,
        "changed_hypotheses": changed_hypotheses,
        "total_changed": total_changed,
        "total_words": total_words,
        "synonym_available": synonym_available,
    }
    print_stats("SAVED", corruption, severity, rate, stats)
    return out, stats


def validate_and_measure_corruption(path, clean_rows):
    total_changed = 0
    total_words = 0
    synonym_available = 0
    changed_samples = 0
    changed_premises = 0
    changed_hypotheses = 0
    rows = 0

    with path.open("r", encoding="utf-8") as f:
        for expected_idx, line in enumerate(f):
            rec = json.loads(line)

            if expected_idx >= len(clean_rows):
                raise ValueError(f"Too many rows in {path}")

            clean = clean_rows[expected_idx]

            if int(rec["sample_index"]) != expected_idx:
                raise ValueError(
                    f"sample_index mismatch in {path} at row {expected_idx}"
                )

            if int(rec["label"]) != int(clean["label"]):
                raise ValueError(
                    f"label mismatch in {path} at row {expected_idx}"
                )

            premise_changed = rec["premise"] != clean["premise"]
            hypothesis_changed = rec["hypothesis"] != clean["hypothesis"]

            changed_premises += int(premise_changed)
            changed_hypotheses += int(hypothesis_changed)
            changed_samples += int(premise_changed or hypothesis_changed)

            total_changed += (
                int(rec.get("premise_num_changed", 0))
                + int(rec.get("hypothesis_num_changed", 0))
            )
            total_words += (
                int(rec.get("premise_num_words", 0))
                + int(rec.get("hypothesis_num_words", 0))
            )
            synonym_available += (
                int(rec.get("premise_synonym_available", 0))
                + int(rec.get("hypothesis_synonym_available", 0))
            )
            rows += 1

    if rows != len(clean_rows):
        raise ValueError(
            f"Row count mismatch in {path}: {rows} != {len(clean_rows)}"
        )

    return {
        "rows": rows,
        "changed_samples": changed_samples,
        "changed_premises": changed_premises,
        "changed_hypotheses": changed_hypotheses,
        "total_changed": total_changed,
        "total_words": total_words,
        "synonym_available": synonym_available,
    }


def print_stats(prefix, corruption, severity, target_rate, stats):
    total_words = stats["total_words"]
    realized = (
        stats["total_changed"] / total_words
        if total_words else 0.0
    )
    mean_changed = (
        stats["total_changed"] / stats["rows"]
        if stats["rows"] else 0.0
    )

    msg = (
        f"{prefix} dataset: {corruption:16s} "
        f"severity={severity} rows={stats['rows']} "
        f"changed_samples={stats['changed_samples']} "
        f"target_rate={target_rate:.4f} "
        f"realized_rate={realized:.4f} "
        f"mean_changed={mean_changed:.3f}"
    )

    if corruption == "synonym_replace" and total_words:
        msg += (
            f" synonym_available_rate="
            f"{stats['synonym_available']/total_words:.4f}"
        )

    print(msg)


def write_manifest(clean_source, clean_rows, paths):
    manifest = {
        "task": "mnli",
        "source_split": "validation_matched",
        "clean_source": clean_source,
        "global_seed": GLOBAL_SEED,
        "generator_version": 2,
        "severity_rates": SEVERITY_RATES,
        "corruptions": list(CORRUPTIONS),
        "num_samples": len(clean_rows),
        "fields_corrupted": ["premise", "hypothesis"],
        "files": {
            f"{c}/severity_{s}": str(path)
            for (c, s), path in paths.items()
        },
    }

    CORRUPTION_ROOT.mkdir(parents=True, exist_ok=True)
    with (CORRUPTION_ROOT / "manifest.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def build_all_corruptions(
    clean_rows,
    clean_source,
    overwrite=False,
    only_synonym=False,
):
    paths = {}

    for corruption in CORRUPTIONS:
        for severity in SEVERITY_RATES:
            p = corruption_file(corruption, severity)

            if only_synonym and corruption != "synonym_replace":
                if not p.exists():
                    raise FileNotFoundError(
                        "Cannot preserve missing existing corruption file:\n"
                        f"{p}"
                    )
                paths[(corruption, severity)] = p
                continue

            path, _ = generate_one_corruption(
                clean_rows,
                corruption,
                severity,
                overwrite=(
                    True if only_synonym else overwrite
                ),
            )
            paths[(corruption, severity)] = path

    write_manifest(
        clean_source=clean_source,
        clean_rows=clean_rows,
        paths=paths,
    )
    return paths


# ============================================================================
# Prediction dataset / exact model tokenizers
# ============================================================================

def load_frozen_rows(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for expected_idx, line in enumerate(f):
            rec = json.loads(line)
            if int(rec["sample_index"]) != expected_idx:
                raise ValueError(
                    f"Noncanonical sample index in {path}: {expected_idx}"
                )
            rows.append(
                {
                    "sample_index": expected_idx,
                    "premise": str(rec["premise"]),
                    "hypothesis": str(rec["hypothesis"]),
                    "label": int(rec["label"]),
                }
            )
    return rows


class FrozenMNLIDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=MAX_LENGTH):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        encoded = self.tokenizer(
            row["premise"],
            row["hypothesis"],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )

        item = {
            key: torch.tensor(value, dtype=torch.long)
            for key, value in encoded.items()
        }
        item["labels"] = torch.tensor(
            row["label"], dtype=torch.long
        )
        item["sample_index"] = torch.tensor(
            row["sample_index"], dtype=torch.long
        )
        return item


def make_collate_fn(tokenizer):
    def collate(batch):
        labels = torch.stack([x.pop("labels") for x in batch])
        sample_indices = torch.stack(
            [x.pop("sample_index") for x in batch]
        )

        padded = tokenizer.pad(
            batch,
            padding=True,
            return_tensors="pt",
        )
        padded["labels"] = labels
        padded["sample_indices"] = sample_indices
        return padded

    return collate


def build_frozen_loader(rows, tokenizer):
    dataset = FrozenMNLIDataset(rows, tokenizer)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=make_collate_fn(tokenizer),
    )


def discover_prediction_jobs():
    jobs = []

    for spec in MODEL_SPECS:
        tokenizer_path = Path(spec["tokenizer_path"])
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Tokenizer path missing:\n{tokenizer_path}"
            )

        for augmentation in AUGMENTATIONS:
            for model_id in MODEL_IDS:
                checkpoint = (
                    MODEL_ROOT
                    / spec["folder"]
                    / augmentation
                    / model_id
                    / "final_model"
                )

                if not checkpoint.exists():
                    raise FileNotFoundError(
                        f"Expected final_model directory missing:\n{checkpoint}"
                    )

                jobs.append(
                    {
                        **spec,
                        "augmentation": augmentation,
                        "model_id": model_id,
                        "checkpoint": checkpoint,
                    }
                )

    if len(jobs) != 12:
        raise RuntimeError(
            f"Expected 12 MNLI final models, found {len(jobs)}"
        )

    return jobs


def prediction_output_path(
    corruption,
    severity,
    job,
):
    return (
        PRED_ROOT
        / corruption
        / f"severity_{severity}"
        / job["folder"]
        / job["augmentation"]
        / job["model_id"]
        / "final_model_predictions.npz"
    )


def extract_logits(output):
    if torch.is_tensor(output):
        return output

    if hasattr(output, "logits"):
        return output.logits

    if isinstance(output, Mapping):
        if "logits" not in output:
            raise KeyError("Model output mapping has no logits.")
        return output["logits"]

    if isinstance(output, (tuple, list)):
        if not output:
            raise ValueError("Empty model output tuple/list.")
        return output[0]

    raise TypeError(
        f"Unsupported model output type: {type(output)}"
    )


@torch.no_grad()
def predict_model(model, loader):
    model.eval()

    all_probs = []
    all_labels = []
    all_indices = []

    for batch in loader:
        labels = batch.pop("labels")
        sample_indices = batch.pop("sample_indices")

        inputs = {
            key: value.to(DEVICE, non_blocking=True)
            if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

        logits = extract_logits(model(**inputs))

        if logits.ndim != 2:
            raise ValueError(
                f"Expected logits (N,C), got {tuple(logits.shape)}"
            )

        probs = torch.softmax(logits, dim=1)

        all_probs.append(
            probs.detach().cpu().numpy().astype(np.float32)
        )
        all_labels.append(
            labels.detach().cpu().numpy().astype(np.int64)
        )
        all_indices.append(
            sample_indices.detach().cpu().numpy().astype(np.int64)
        )

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    sample_indices = np.concatenate(all_indices, axis=0)
    predictions = np.argmax(probs, axis=1).astype(np.int64)

    if not np.array_equal(
        sample_indices,
        np.arange(len(sample_indices), dtype=np.int64),
    ):
        raise ValueError(
            "MNLI corruption DataLoader changed sample order."
        )

    return probs, predictions, labels, sample_indices


def cache_valid(path, expected_n):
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
            indices = np.asarray(data["sample_indices"])

            if probs.ndim != 2 or probs.shape[0] != expected_n:
                return False
            if predictions.shape != (expected_n,):
                return False
            if labels.shape != (expected_n,):
                return False
            if not np.array_equal(
                indices,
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
    sample_indices,
    corruption,
    severity,
    job,
    corruption_path,
):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.parent / f"{output.stem}.tmp.npz"

    accuracy = float(np.mean(predictions == labels))

    np.savez_compressed(
        temp,
        probs=probs,
        predictions=predictions,
        labels=labels,
        accuracy=np.float32(accuracy),
        sample_indices=sample_indices,
        dataset=np.asarray("mnli"),
        source_split=np.asarray("validation_matched"),
        corruption=np.asarray(corruption),
        severity=np.int32(severity),
        architecture=np.asarray(job["architecture"]),
        architecture_folder=np.asarray(job["folder"]),
        augmentation=np.asarray(job["augmentation"]),
        model_id=np.asarray(job["model_id"]),
        checkpoint=np.asarray("final_model"),
        model_path=np.asarray(str(job["checkpoint"])),
        tokenizer_path=np.asarray(str(job["tokenizer_path"])),
        corruption_dataset_path=np.asarray(str(corruption_path)),
        preprocessing=np.asarray(
            "Local final-model tokenizer; sentence-pair tokenization; "
            "validation_matched; max_length=128; deterministic row order"
        ),
        batch_size=np.int32(BATCH_SIZE),
        num_samples=np.int32(len(labels)),
    )

    temp.replace(output)
    return accuracy


def run_predictions(
    corruption_paths,
    overwrite=False,
    only_corruption=None,
    only_severity=None,
):
    jobs = discover_prediction_jobs()

    selected = []
    for (corruption, severity), path in corruption_paths.items():
        if only_corruption and corruption != only_corruption:
            continue
        if only_severity and severity != only_severity:
            continue
        selected.append((corruption, severity, path))

    expected = len(selected) * len(jobs)

    print()
    print(
        f"Prediction jobs: {expected} = "
        f"{len(selected)} conditions x {len(jobs)} models"
    )

    tokenizers = {}
    saved = 0
    skipped = 0
    failed = 0
    failures = []

    for cond_idx, (
        corruption,
        severity,
        corruption_path,
    ) in enumerate(selected, start=1):

        rows = load_frozen_rows(corruption_path)
        expected_n = len(rows)

        print()
        print("=" * 80)
        print(
            f"CONDITION {cond_idx}/{len(selected)}: "
            f"{corruption} / severity_{severity}"
        )
        print(f"Rows: {expected_n}")
        print("=" * 80)

        for job_idx, job in enumerate(jobs, start=1):
            output = prediction_output_path(
                corruption,
                severity,
                job,
            )

            if not overwrite and cache_valid(output, expected_n):
                print(
                    f"[SKIP {job_idx:02d}/12] "
                    f"{job['folder']} / {job['augmentation']} / "
                    f"{job['model_id']}"
                )
                skipped += 1
                continue

            model = None

            try:
                tokenizer_key = str(job["tokenizer_path"])
                if tokenizer_key not in tokenizers:
                    print(
                        f"[TOKENIZER] Loading {job['architecture']} tokenizer: "
                        f"{job['tokenizer_path']}"
                    )
                    tokenizers[tokenizer_key] = AutoTokenizer.from_pretrained(
                        str(job["tokenizer_path"]),
                        local_files_only=True,
                        use_fast=True,
                    )

                tokenizer = tokenizers[tokenizer_key]
                loader = build_frozen_loader(rows, tokenizer)

                print(
                    f">>> JOB {job_idx:02d}/12: "
                    f"{job['folder']} / {job['augmentation']} / "
                    f"{job['model_id']}"
                )

                model = load_model_from_path(
                    dataset_name="mnli",
                    architecture=job["architecture"],
                    checkpoint_path=str(job["checkpoint"]),
                    device=DEVICE,
                )

                probs, predictions, labels, sample_indices = (
                    predict_model(model, loader)
                )

                accuracy = save_prediction_cache(
                    output=output,
                    probs=probs,
                    predictions=predictions,
                    labels=labels,
                    sample_indices=sample_indices,
                    corruption=corruption,
                    severity=severity,
                    job=job,
                    corruption_path=corruption_path,
                )

                print(
                    f"    accuracy={accuracy:.6f} "
                    f"SAVED={output}"
                )
                saved += 1

            except Exception as exc:
                failed += 1
                failures.append(
                    (
                        corruption,
                        severity,
                        job["folder"],
                        job["augmentation"],
                        job["model_id"],
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                print(
                    f"    FAILED: {type(exc).__name__}: {exc}"
                )

            finally:
                if model is not None:
                    del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print()
    print("=" * 80)
    print("MNLI CORRUPTION PREDICTION SUMMARY")
    print("=" * 80)
    print(f"Expected : {expected}")
    print(f"Saved    : {saved}")
    print(f"Skipped  : {skipped}")
    print(f"Failed   : {failed}")
    print(f"Root     : {PRED_ROOT}")

    if failures:
        print()
        print("Failures:")
        for item in failures:
            print("  -", item)

    if failed:
        raise RuntimeError(
            f"{failed} MNLI corruption prediction jobs failed."
        )

    if saved + skipped != expected:
        raise RuntimeError(
            "Saved + skipped does not equal expected."
        )

    print("All selected MNLI corruption prediction caches are present.")


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=(
            "generate",
            "regenerate-synonym",
            "predict",
            "all",
        ),
        default="all",
    )
    parser.add_argument(
        "--overwrite-datasets",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite-predictions",
        action="store_true",
    )
    parser.add_argument(
        "--only-corruption",
        choices=CORRUPTIONS,
        default=None,
    )
    parser.add_argument(
        "--only-severity",
        type=int,
        choices=tuple(SEVERITY_RATES),
        default=None,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print()
    print("=" * 80)
    print("RQ4 NLP - MNLI CONTROLLED CORRUPTION")
    print("=" * 80)
    print(f"MNLI data root    : {MNLI_ROOT}")
    print(f"Corruption root   : {CORRUPTION_ROOT}")
    print(f"Prediction root   : {PRED_ROOT}")
    print(f"Model root        : {MODEL_ROOT}")
    print(f"Corruptions       : {CORRUPTIONS}")
    print(f"Severity rates    : {SEVERITY_RATES}")
    print(f"Global seed       : {GLOBAL_SEED}")
    print(f"Stage             : {args.stage}")
    print(f"Device            : {DEVICE}")

    print()
    print("[1] Recovering clean MNLI validation_matched raw rows...")
    clean_rows, clean_source = discover_raw_mnli_rows()

    if not clean_rows:
        raise RuntimeError("Recovered zero MNLI clean rows.")

    labels = sorted({int(row["label"]) for row in clean_rows})

    print(f"Clean source      : {clean_source}")
    print(f"Clean rows        : {len(clean_rows)}")
    print(f"Clean label set   : {labels}")

    if labels != [0, 1, 2]:
        raise ValueError(
            f"Expected MNLI labels [0,1,2], got {labels}"
        )

    if args.stage == "regenerate-synonym":
        paths = build_all_corruptions(
            clean_rows=clean_rows,
            clean_source=clean_source,
            overwrite=False,
            only_synonym=True,
        )
        print()
        print("Synonym replacement datasets overwritten successfully.")
        print("Other MNLI corruption datasets were preserved.")
        print("Manifest updated.")
        return

    if args.stage in ("generate", "all"):
        paths = build_all_corruptions(
            clean_rows=clean_rows,
            clean_source=clean_source,
            overwrite=args.overwrite_datasets,
            only_synonym=False,
        )
    else:
        paths = {}
        for corruption in CORRUPTIONS:
            for severity in SEVERITY_RATES:
                p = corruption_file(corruption, severity)
                if not p.exists():
                    raise FileNotFoundError(
                        f"Missing fixed MNLI corruption dataset:\n{p}\n"
                        "Run --stage generate first."
                    )
                validate_and_measure_corruption(p, clean_rows)
                paths[(corruption, severity)] = p

    print()
    print(
        f"Fixed MNLI corruption datasets ready: "
        f"{len(paths)} (expected 20)"
    )

    if args.stage in ("predict", "all"):
        run_predictions(
            corruption_paths=paths,
            overwrite=args.overwrite_predictions,
            only_corruption=args.only_corruption,
            only_severity=args.only_severity,
        )
    else:
        print()
        print("Generation-only stage completed.")
        print("Inspect realized rates before running --stage predict.")


if __name__ == "__main__":
    main()
