#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RQ4 NLP - MNLI fixed adversarial dataset + prediction cache generator

Design
------
The adversarial inputs are generated ONCE against one fixed reference model
for the MNLI task. Every compared model then evaluates exactly the same
frozen adversarial texts.

Attacks
-------
1. textfooler_like
   Word-level synonym substitution. Candidate substitutions come from expanded deterministic offline
   lexicons plus local WordNet when it is already installed. Words are ranked by deletion-based
   importance under the fixed reference model. A replacement is accepted
   greedily when it reduces the reference model's probability assigned to
   the original clean prediction. Generation stops when the reference model
   changes prediction or no improving candidate remains.

2. deepwordbug_like
   Character-level perturbation. Words are ranked by deletion-based
   importance under the fixed reference model. Candidate character edits
   (adjacent swap, deletion, duplication) are tested greedily. Generation
   stops when the reference model changes prediction or the edit budget is
   exhausted.

Why "*_like"?
-------------
This file implements self-contained, deterministic attacks inspired by the
core perturbation mechanisms of TextFooler and DeepWordBug. It deliberately
does NOT claim bit-for-bit equivalence to a particular TextAttack version.
This avoids an external-package/version dependency and makes the exact attack
used in the paper fully auditable from this source file.

Eligibility
-----------
By default, attack generation uses the first N CLEAN-CORRECT examples under
the fixed reference model. This is important: adversarial attack success is
defined relative to a sample the reference model originally classified
correctly.

Default N:
    1000 eligible clean-correct samples per attack.

Fixed reference model
---------------------
Default:
    BERT-base-uncased / aug1 / model1 / final_model

This is ONE reference model for the task, not one reference model per
architecture. Therefore LSTM-vs-GRU comparisons still evaluate the same
adversarial X_adv.

Compared models
---------------
LSTM + GRU
x aug1 + aug2
x model1 + model2 + model3
x final_model
= 12 final models.

Files
-----
Frozen adversarial datasets:
    <workspace>/generated_datasets/mnli_adversarial/
        textfooler_like/test.jsonl
        deepwordbug_like/test.jsonl
        manifest.json

Preprocessing:
    Clean/adversarial text is always processed by the project's own
    datasets.mnli sentence-pair collator and each target model tokenizer.
    The clean test.jsonl is never overwritten.

Prediction caches:
    <workspace>/saved_predictions/rq4_adversarial_nlp/mnli/
        <attack>/<arch>/<aug>/<model_id>/final_predictions.npz

Stages
------
--stage generate
    Generate/reuse fixed adversarial datasets.

--stage predict
    Predict all compared models on already-frozen adversarial datasets.

--stage all
    Generate then predict.

Recommended workflow
--------------------
1. Smoke-test generation on 20 eligible examples:
       python ...py --stage generate --num-samples 20 --overwrite-datasets

2. Inspect output.

3. Generate the final frozen 1000-example sets:
       python ...py --stage generate --num-samples 1000 --overwrite-datasets

4. Test prediction for one attack:
       python ...py --stage predict --only-attack textfooler_like

5. Run all predictions:
       python ...py --stage predict

Important
---------
If you generate with --num-samples 20 for a smoke test, you MUST regenerate
with --num-samples 1000 --overwrite-datasets before the final experiment.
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
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from models.loader import load_model_from_path


# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(runtime_root())
DATA_ROOT = Path(legacy_path('datasets'))

MNLI_CLEAN = DATA_ROOT / "mnli" / "validation_matched-00000-of-00001.parquet"
ADV_ROOT = Path(legacy_path("generated_datasets/mnli_adversarial"))

MODEL_ROOT = Path(legacy_path('saved_models/mnli'))
PRED_ROOT = Path(legacy_path('saved_predictions/rq4_adversarial_nlp/mnli'))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
NUM_WORKERS = 4
PIN_MEMORY = True

GLOBAL_SEED = 20260930
DEFAULT_NUM_SAMPLES = 1000

ATTACKS = (
    "textfooler_like",
    "deepwordbug_like",
)

ARCHITECTURES = ("bert_base_uncased", "albert_base_v2")
AUGMENTATIONS = ("aug1", "aug2")
MODEL_IDS = ("model1", "model2", "model3")

REFERENCE_ARCH = "bert_base_uncased"
REFERENCE_AUG = "aug1"
REFERENCE_MODEL_ID = "model1"
REFERENCE_CHECKPOINT = (
    MODEL_ROOT
    / REFERENCE_ARCH
    / REFERENCE_AUG
    / REFERENCE_MODEL_ID
    / "final_model"
)

# Attack budgets.
TEXTFOOLER_MAX_CHANGE_RATE = 0.30
DEEPWORDBUG_MAX_CHANGE_RATE = 0.20

# To keep generation practical while still ranking enough tokens.
MAX_IMPORTANCE_WORDS = 64

TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)?|[^\w\s]",
    re.UNICODE,
)
WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")


# ============================================================================
# Fixed synonym lexicon
# ============================================================================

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
    "market": ["trade"],
    "markets": ["trades"],
    "stock": ["share"],
    "stocks": ["shares"],
    "shares": ["stocks"],
    "bank": ["lender"],
    "banks": ["lenders"],
    "economy": ["market"],
    "economic": ["financial"],
    "financial": ["economic"],
    "technology": ["tech"],
    "computer": ["machine"],
    "computers": ["machines"],
    "software": ["program"],
    "internet": ["web"],
    "phone": ["telephone"],
    "phones": ["telephones"],
    "game": ["match"],
    "games": ["matches"],
    "sport": ["athletics"],
    "sports": ["athletics"],
    "player": ["competitor"],
    "players": ["competitors"],
    "coach": ["trainer"],
    "season": ["campaign"],
    "war": ["conflict"],
    "wars": ["conflicts"],
    "military": ["armed"],
    "security": ["safety"],
    "research": ["study"],
    "study": ["research"],
    "scientist": ["researcher"],
    "scientists": ["researchers"],
    "space": ["cosmos"],
    "health": ["wellness"],
    "drug": ["medicine"],
    "drugs": ["medicines"],
}


# ============================================================================
# Enhanced deterministic word-level candidate generation
# ============================================================================

# Extra news-domain/general substitutions. These supplement SYNONYMS above.
# They are deliberately conservative single-token alternatives whenever
# possible because MNLI uses a word-level LSTM/GRU vocabulary.
EXTRA_SYNONYMS = {
    "report": ["account", "statement"],
    "reports": ["accounts", "statements"],
    "reported": ["stated", "announced"],
    "announce": ["declare", "state"],
    "announced": ["declared", "stated"],
    "announcement": ["statement", "declaration"],
    "news": ["report"],
    "according": ["per"],
    "plan": ["scheme", "proposal"],
    "plans": ["proposals", "schemes"],
    "planned": ["proposed"],
    "deal": ["agreement", "arrangement"],
    "deals": ["agreements", "arrangements"],
    "agreement": ["deal", "accord"],
    "agreements": ["deals", "accords"],
    "offer": ["proposal", "bid"],
    "offers": ["proposals", "bids"],
    "offered": ["proposed"],
    "bid": ["offer"],
    "bids": ["offers"],
    "sale": ["deal"],
    "sales": ["selling"],
    "profit": ["gain", "earnings"],
    "profits": ["gains", "earnings"],
    "loss": ["deficit"],
    "losses": ["deficits"],
    "revenue": ["income"],
    "revenues": ["income"],
    "earnings": ["income", "profit"],
    "cost": ["expense", "price"],
    "costs": ["expenses", "prices"],
    "rate": ["level"],
    "rates": ["levels"],
    "growth": ["expansion"],
    "decline": ["drop", "decrease"],
    "drop": ["decline", "fall"],
    "dropped": ["fell", "declined"],
    "fell": ["declined", "dropped"],
    "rose": ["increased", "climbed"],
    "climbed": ["rose", "increased"],
    "gain": ["increase", "rise"],
    "gains": ["increases", "rises"],
    "share": ["stock"],
    "trade": ["commerce"],
    "trading": ["commerce"],
    "investor": ["shareholder"],
    "investors": ["shareholders"],
    "industry": ["sector"],
    "industries": ["sectors"],
    "firm": ["company"],
    "firms": ["companies"],
    "maker": ["producer"],
    "makers": ["producers"],
    "product": ["item", "goods"],
    "products": ["items", "goods"],
    "service": ["offering"],
    "services": ["offerings"],
    "customer": ["client"],
    "customers": ["clients"],
    "consumer": ["buyer"],
    "consumers": ["buyers"],
    "chief": ["head", "leader"],
    "leader": ["chief", "head"],
    "leaders": ["chiefs", "heads"],
    "president": ["leader"],
    "executive": ["manager"],
    "executives": ["managers"],
    "manager": ["executive"],
    "workers": ["employees"],
    "worker": ["employee"],
    "employee": ["worker"],
    "employees": ["workers"],
    "cut": ["reduce"],
    "cuts": ["reduces"],
    "cutting": ["reducing"],
    "reduce": ["cut", "decrease"],
    "reduced": ["cut", "decreased"],
    "raise": ["increase", "lift"],
    "raised": ["increased", "lifted"],
    "launch": ["introduce", "release"],
    "launched": ["introduced", "released"],
    "release": ["launch", "issue"],
    "released": ["launched", "issued"],
    "develop": ["create", "build"],
    "developed": ["created", "built"],
    "development": ["creation"],
    "system": ["framework"],
    "systems": ["frameworks"],
    "network": ["system"],
    "networks": ["systems"],
    "device": ["equipment"],
    "devices": ["equipment"],
    "chip": ["processor"],
    "chips": ["processors"],
    "computer": ["machine"],
    "mobile": ["portable"],
    "wireless": ["mobile"],
    "online": ["internet"],
    "website": ["site"],
    "websites": ["sites"],
    "data": ["information"],
    "information": ["data"],
    "program": ["software"],
    "programs": ["software"],
    "user": ["customer"],
    "users": ["customers"],
    "researchers": ["scientists"],
    "researcher": ["scientist"],
    "study": ["research"],
    "studies": ["research"],
    "test": ["trial"],
    "tests": ["trials"],
    "tested": ["examined"],
    "scientific": ["research"],
    "spacecraft": ["craft"],
    "mission": ["operation"],
    "missions": ["operations"],
    "earth": ["world"],
    "planet": ["world"],
    "energy": ["power"],
    "power": ["energy"],
    "oil": ["petroleum"],
    "gas": ["fuel"],
    "fuel": ["energy"],
    "health": ["wellness"],
    "medical": ["health"],
    "medicine": ["drug"],
    "disease": ["illness"],
    "diseases": ["illnesses"],
    "virus": ["infection"],
    "viruses": ["infections"],
    "drug": ["medicine"],
    "drugs": ["medicines"],
    "team": ["squad"],
    "teams": ["squads"],
    "club": ["team"],
    "clubs": ["teams"],
    "match": ["game"],
    "matches": ["games"],
    "game": ["match"],
    "games": ["matches"],
    "player": ["athlete"],
    "players": ["athletes"],
    "coach": ["trainer"],
    "coaches": ["trainers"],
    "championship": ["title"],
    "tournament": ["competition"],
    "race": ["contest"],
    "races": ["contests"],
    "victory": ["win"],
    "victories": ["wins"],
    "defeat": ["loss"],
    "defeated": ["beat"],
    "beat": ["defeated"],
    "war": ["conflict"],
    "conflict": ["war"],
    "fighting": ["combat"],
    "attack": ["assault"],
    "attacks": ["assaults"],
    "attacked": ["assaulted"],
    "troops": ["forces"],
    "forces": ["troops"],
    "army": ["military"],
    "military": ["armed"],
    "government": ["administration"],
    "minister": ["official"],
    "officials": ["authorities"],
    "authority": ["official"],
    "authorities": ["officials"],
    "law": ["rule"],
    "laws": ["rules"],
    "court": ["tribunal"],
    "courts": ["tribunals"],
    "election": ["vote"],
    "elections": ["votes"],
    "vote": ["ballot"],
    "votes": ["ballots"],
    "meeting": ["session"],
    "meetings": ["sessions"],
    "talks": ["discussions"],
    "talk": ["discussion"],
    "conference": ["meeting"],
    "decision": ["choice"],
    "decisions": ["choices"],
    "support": ["backing"],
    "supported": ["backed"],
    "oppose": ["resist"],
    "opposed": ["resisted"],
    "claim": ["assertion"],
    "claims": ["assertions"],
    "claimed": ["asserted"],
    "deny": ["reject"],
    "denied": ["rejected"],
    "warn": ["caution"],
    "warned": ["cautioned"],
    "expect": ["anticipate"],
    "expected": ["anticipated"],
    "seek": ["pursue"],
    "seeks": ["pursues"],
    "sought": ["pursued"],
    "allow": ["permit"],
    "allowed": ["permitted"],
    "ban": ["prohibit"],
    "banned": ["prohibited"],
    "stop": ["halt"],
    "stopped": ["halted"],
    "continue": ["proceed"],
    "continued": ["proceeded"],
    "create": ["make"],
    "created": ["made"],
    "improve": ["enhance"],
    "improved": ["enhanced"],
    "expand": ["grow"],
    "expanded": ["grew"],
    "fall": ["drop", "decline"],
    "falls": ["drops", "declines"],
    "rise": ["increase", "gain"],
    "rises": ["increases", "gains"],
}

# Optional local WordNet support. No nltk download is ever attempted.
_WORDNET = None
_WORDNET_CHECKED = False


def get_local_wordnet():
    global _WORDNET, _WORDNET_CHECKED

    if _WORDNET_CHECKED:
        return _WORDNET

    _WORDNET_CHECKED = True

    try:
        from nltk.corpus import wordnet as wn
        # Force a tiny corpus access now so missing local data is detected.
        _ = wn.synsets("news")
        _WORDNET = wn
        print(
            "Word-level attack: local NLTK WordNet detected; "
            "using it as an additional offline synonym source."
        )
    except Exception:
        _WORDNET = None
        print(
            "Word-level attack: local NLTK WordNet not available; "
            "continuing with the built-in deterministic lexicons."
        )

    return _WORDNET


def simple_morphological_candidates(word_lower):
    """
    Conservative morphology-aware alternatives for common English forms.
    These are only candidate expansions; model scoring still decides whether
    a candidate is accepted.
    """
    out = []

    if word_lower.endswith("ies") and len(word_lower) > 4:
        stem = word_lower[:-3] + "y"
        for table in (SYNONYMS, EXTRA_SYNONYMS):
            for repl in table.get(stem, []):
                if repl.endswith("y"):
                    out.append(repl[:-1] + "ies")
                else:
                    out.append(repl + "s")

    if word_lower.endswith("s") and len(word_lower) > 3:
        stem = word_lower[:-1]
        for table in (SYNONYMS, EXTRA_SYNONYMS):
            for repl in table.get(stem, []):
                if repl.endswith("s"):
                    out.append(repl)
                else:
                    out.append(repl + "s")

    if word_lower.endswith("ed") and len(word_lower) > 4:
        stem = word_lower[:-2]
        for table in (SYNONYMS, EXTRA_SYNONYMS):
            for repl in table.get(stem, []):
                if repl.endswith("e"):
                    out.append(repl + "d")
                else:
                    out.append(repl + "ed")

    if word_lower.endswith("ing") and len(word_lower) > 5:
        stem = word_lower[:-3]
        for table in (SYNONYMS, EXTRA_SYNONYMS):
            for repl in table.get(stem, []):
                if repl.endswith("e"):
                    out.append(repl[:-1] + "ing")
                else:
                    out.append(repl + "ing")

    return out


def synonym_candidates(source, max_candidates=12):
    """
    Deterministic candidate union:
      1. original built-in lexicon;
      2. expanded news-domain lexicon;
      3. conservative morphology expansion;
      4. local WordNet, when already installed.

    No internet access and no runtime corpus download.
    """
    lower = source.lower()
    candidates = []

    candidates.extend(SYNONYMS.get(lower, []))
    candidates.extend(EXTRA_SYNONYMS.get(lower, []))
    candidates.extend(simple_morphological_candidates(lower))

    wn = get_local_wordnet()
    if wn is not None:
        try:
            for synset in wn.synsets(lower):
                for lemma in synset.lemmas():
                    candidate = lemma.name().replace("_", " ").strip().lower()

                    # MNLI LSTM/GRU is word-tokenized. Keep single-token
                    # alphabetic candidates to avoid injecting phrases.
                    if (
                        candidate
                        and " " not in candidate
                        and candidate.isalpha()
                        and candidate != lower
                    ):
                        candidates.append(candidate)

                    if len(candidates) >= max_candidates * 3:
                        break
                if len(candidates) >= max_candidates * 3:
                    break
        except Exception:
            pass

    # Stable dedup + basic safeguards.
    seen = set()
    result = []

    for candidate in candidates:
        candidate = str(candidate).strip().lower()

        if not candidate:
            continue
        if candidate == lower:
            continue
        if not candidate.replace("-", "").isalpha():
            continue
        if candidate in seen:
            continue

        seen.add(candidate)
        result.append(
            preserve_case(source, candidate)
        )

        if len(result) >= max_candidates:
            break

    return result


# ============================================================================
# Text utilities
# ============================================================================

def tokenize_words(text: str) -> List[str]:
    return TOKEN_RE.findall(str(text))


def detokenize(tokens: List[str]) -> str:
    if not tokens:
        return ""
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)
    text = re.sub(r"\s+'", "'", text)
    return text.strip()


def word_positions(tokens: List[str]) -> List[int]:
    return [
        i for i, token in enumerate(tokens)
        if WORD_RE.match(token)
    ]


def preserve_case(source: str, replacement: str) -> str:
    if source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def stable_rng(*parts):
    raw = "|".join(str(x) for x in (GLOBAL_SEED,) + parts)
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big", signed=False)
    return random.Random(seed)


# ============================================================================
# Clean MNLI data
# ============================================================================

def load_clean_rows():
    """Load validation_matched through the project's authoritative MNLIDataset."""
    from datasets.mnli import MNLIDataset

    dataset = MNLIDataset(split="validation_matched")
    rows = [
        {
            "sample_index": i,
            "premise": str(dataset.premises[i]),
            "hypothesis": str(dataset.hypotheses[i]),
            "label": int(dataset.labels[i]),
        }
        for i in range(len(dataset))
    ]

    labels = sorted({r["label"] for r in rows})
    if labels != [0, 1, 2]:
        raise ValueError(f"Unexpected MNLI labels: {labels}")
    return rows


# ============================================================================
# Project dataset bridge
# ============================================================================

def build_project_loader_from_rows(rows, tokenizer):
    """Build the exact project sentence-pair loader from in-memory rows."""
    from torch.utils.data import DataLoader, Dataset
    from datasets.mnli import MNLITokenizerCollator, MAX_LENGTH

    class RowsDataset(Dataset):
        def __init__(self, records):
            self.records = records
        def __len__(self):
            return len(self.records)
        def __getitem__(self, idx):
            r = self.records[idx]
            return {
                "premise": str(r["premise"]),
                "hypothesis": str(r["hypothesis"]),
                "label": int(r["label"]),
            }

    return DataLoader(
        RowsDataset(rows),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=MNLITokenizerCollator(tokenizer=tokenizer, max_length=MAX_LENGTH),
    )


# ============================================================================
# Model inference helpers
# ============================================================================

def architecture_key(folder_name):
    if folder_name == "bert_base_uncased":
        return "bert"
    if folder_name == "albert_base_v2":
        return "albert"
    raise ValueError(f"Unknown MNLI architecture folder: {folder_name}")


def load_mnli_model(arch, aug, model_id):
    from transformers import AutoTokenizer

    checkpoint = MODEL_ROOT / arch / aug / model_id / "final_model"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    model = load_model_from_path(
        dataset_name="mnli",
        architecture=architecture_key(arch),
        checkpoint_path=str(checkpoint),
        device=DEVICE,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint), local_files_only=True, use_fast=True
    )
    model.eval()
    return model, tokenizer, checkpoint


def extract_logits(output):
    from collections.abc import Mapping
    if torch.is_tensor(output):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Mapping):
        return output["logits"]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError(f"Unsupported model output type: {type(output)}")


@torch.no_grad()
def predict_rows(model, tokenizer, rows):
    all_probs, all_labels = [], []
    loader = build_project_loader_from_rows(rows, tokenizer)

    for batch in loader:
        labels = batch["labels"].detach().cpu().numpy().astype(np.int64)
        inputs = {
            k: v.to(DEVICE, non_blocking=True)
            for k, v in batch.items()
            if k not in {"labels", "label"}
        }
        logits = extract_logits(model(**inputs))
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs.detach().cpu().numpy().astype(np.float32))
        all_labels.append(labels)

    probs = np.concatenate(all_probs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    preds = np.argmax(probs, axis=1).astype(np.int64)
    if len(preds) != len(rows):
        raise RuntimeError(f"Prediction length mismatch: {len(preds)} != {len(rows)}")
    return probs, preds, labels


def predict_pairs(model, tokenizer, premises, hypotheses, labels=None):
    if labels is None:
        labels = [0] * len(premises)
    rows = [
        {"premise": p, "hypothesis": h, "label": int(y)}
        for p, h, y in zip(premises, hypotheses, labels)
    ]
    return predict_rows(model, tokenizer, rows)


def predict_single_pair(model, tokenizer, premise, hypothesis, label=0):
    probs, preds, _ = predict_pairs(
        model, tokenizer, [premise], [hypothesis], [label]
    )
    return probs[0], int(preds[0])


# ============================================================================
# Eligibility selection
# ============================================================================

def select_clean_correct_rows(reference_model, reference_tokenizer, clean_rows, num_samples):
    print(
        f"Selecting first {num_samples} clean-correct examples "
        f"under fixed reference model..."
    )
    probs, preds, labels = predict_rows(reference_model, reference_tokenizer, clean_rows)
    correct = np.flatnonzero(preds == labels)
    if len(correct) < num_samples:
        raise RuntimeError(
            f"Only {len(correct)} clean-correct examples available; requested {num_samples}."
        )

    selected = []
    for rank, idx in enumerate(correct[:num_samples]):
        row = clean_rows[int(idx)].copy()
        row["attack_index"] = rank
        row["model_label"] = int(labels[idx])
        row["clean_prediction"] = int(preds[idx])
        row["clean_confidence"] = float(probs[idx, preds[idx]])
        selected.append(row)
    print(
        f"Clean-correct available: {len(correct)} / {len(clean_rows)}; "
        f"selected: {len(selected)}"
    )
    return selected


# ============================================================================
# Importance ranking
# ============================================================================

def pair_deletion_importance(
    model, tokenizer, premise_tokens, hypothesis_tokens,
    original_pred, original_prob,
):
    positions = []
    positions += [("premise", p) for p in word_positions(premise_tokens)]
    positions += [("hypothesis", p) for p in word_positions(hypothesis_tokens)]

    if len(positions) > MAX_IMPORTANCE_WORDS:
        chosen = np.linspace(0, len(positions)-1, MAX_IMPORTANCE_WORDS, dtype=int)
        positions = [positions[i] for i in chosen]
    if not positions:
        return []

    premises, hypotheses = [], []
    for field, pos in positions:
        pt, ht = list(premise_tokens), list(hypothesis_tokens)
        if field == "premise":
            pt = pt[:pos] + pt[pos+1:]
        else:
            ht = ht[:pos] + ht[pos+1:]
        premises.append(detokenize(pt))
        hypotheses.append(detokenize(ht))

    probs, _, _ = predict_pairs(
        model, tokenizer, premises, hypotheses, labels=[0]*len(positions)
    )
    scores = [
        float(original_prob - probs[i, original_pred])
        for i in range(len(positions))
    ]
    return sorted(zip(positions, scores), key=lambda x: x[1], reverse=True)


# ============================================================================
# Attack implementations
# ============================================================================

def attack_textfooler_like(model, tokenizer, row):
    label = row["model_label"]
    original_pred = row["clean_prediction"]
    pt = tokenize_words(row["premise"])
    ht = tokenize_words(row["hypothesis"])
    total_words = len(word_positions(pt)) + len(word_positions(ht))
    if total_words == 0:
        return attack_result_no_change(row, "textfooler_like", "no_words")

    original_vec, check_pred = predict_single_pair(
        model, tokenizer, row["premise"], row["hypothesis"], label
    )
    if check_pred != original_pred:
        raise RuntimeError("Reference clean prediction changed unexpectedly.")
    original_prob = float(original_vec[original_pred])
    ranked = pair_deletion_importance(
        model, tokenizer, pt, ht, original_pred, original_prob
    )
    budget = max(1, int(math.ceil(total_words * TEXTFOOLER_MAX_CHANGE_RATE)))
    current_p, current_h = list(pt), list(ht)
    current_prob = original_prob
    operations = []

    for (field, pos), _ in ranked:
        if len(operations) >= budget:
            break
        current = current_p if field == "premise" else current_h
        source = current[pos]
        options = synonym_candidates(source, max_candidates=12)
        if not options:
            continue

        premises, hypotheses, repls = [], [], []
        for repl in options:
            if repl == source:
                continue
            cp, ch = list(current_p), list(current_h)
            (cp if field == "premise" else ch)[pos] = repl
            premises.append(detokenize(cp)); hypotheses.append(detokenize(ch)); repls.append(repl)
        if not repls:
            continue

        probs, preds, _ = predict_pairs(
            model, tokenizer, premises, hypotheses, labels=[label]*len(repls)
        )
        success_idx = [i for i,pred in enumerate(preds) if int(pred) != original_pred]
        best = (min(success_idx, key=lambda i: probs[i, original_pred])
                if success_idx else int(np.argmin(probs[:, original_pred])))
        best_prob = float(probs[best, original_pred])
        if best_prob < current_prob:
            old = current[pos]
            current[pos] = repls[best]
            current_prob = best_prob
            operations.append({
                "field": field, "token_position": int(pos),
                "from": old, "to": repls[best],
            })
            if int(preds[best]) != original_pred:
                return make_attack_result(
                    row, "textfooler_like", detokenize(current_p), detokenize(current_h),
                    int(preds[best]), float(np.max(probs[best])),
                    float(probs[best, original_pred]), len(operations), total_words,
                    True, "success", operations,
                )

    adv_p, adv_h = detokenize(current_p), detokenize(current_h)
    adv_probs, adv_pred = predict_single_pair(model, tokenizer, adv_p, adv_h, label)
    return make_attack_result(
        row, "textfooler_like", adv_p, adv_h, adv_pred,
        float(np.max(adv_probs)), float(adv_probs[original_pred]),
        len(operations), total_words, adv_pred != original_pred,
        "success" if adv_pred != original_pred else "budget_or_candidates_exhausted",
        operations,
    )


def character_candidates(word, rng):
    candidates = []
    if len(word) >= 2:
        ps=list(range(len(word)-1)); rng.shuffle(ps)
        for j in ps[:2]:
            c=list(word); c[j],c[j+1]=c[j+1],c[j]; candidates.append(("swap","".join(c)))
    if len(word) >= 3:
        ps=list(range(len(word))); rng.shuffle(ps)
        for j in ps[:2]: candidates.append(("delete",word[:j]+word[j+1:]))
    if len(word) >= 2:
        ps=list(range(len(word))); rng.shuffle(ps)
        for j in ps[:1]: candidates.append(("duplicate",word[:j]+word[j]+word[j:]))
    seen=set(); out=[]
    for op,c in candidates:
        if c and c != word and c not in seen:
            seen.add(c); out.append((op,c))
    return out


def attack_deepwordbug_like(model, tokenizer, row):
    label = row["model_label"]
    original_pred = row["clean_prediction"]
    pt = tokenize_words(row["premise"]); ht = tokenize_words(row["hypothesis"])
    total_words = len(word_positions(pt)) + len(word_positions(ht))
    if total_words == 0:
        return attack_result_no_change(row, "deepwordbug_like", "no_words")
    original_vec, check_pred = predict_single_pair(
        model, tokenizer, row["premise"], row["hypothesis"], label
    )
    if check_pred != original_pred:
        raise RuntimeError("Reference clean prediction changed unexpectedly.")
    original_prob=float(original_vec[original_pred])
    ranked=pair_deletion_importance(model, tokenizer, pt, ht, original_pred, original_prob)
    budget=max(1,int(math.ceil(total_words*DEEPWORDBUG_MAX_CHANGE_RATE)))
    current_p,current_h=list(pt),list(ht); current_prob=original_prob; operations=[]

    for (field,pos),_ in ranked:
        if len(operations)>=budget: break
        current=current_p if field=="premise" else current_h
        source=current[pos]
        rng=stable_rng("deepwordbug_like",row["sample_index"],field,pos,len(operations))
        options=character_candidates(source,rng)
        if not options: continue
        premises=[]; hypotheses=[]; ops=[]
        for op,repl in options:
            cp,ch=list(current_p),list(current_h); (cp if field=="premise" else ch)[pos]=repl
            premises.append(detokenize(cp)); hypotheses.append(detokenize(ch)); ops.append((op,repl))
        probs,preds,_=predict_pairs(model,tokenizer,premises,hypotheses,labels=[label]*len(ops))
        success_idx=[i for i,pred in enumerate(preds) if int(pred)!=original_pred]
        best=(min(success_idx,key=lambda i: probs[i,original_pred])
              if success_idx else int(np.argmin(probs[:,original_pred])))
        best_prob=float(probs[best,original_pred])
        if best_prob<current_prob:
            op,repl=ops[best]; old=current[pos]; current[pos]=repl; current_prob=best_prob
            operations.append({"field":field,"token_position":int(pos),"operation":op,"from":old,"to":repl})
            if int(preds[best])!=original_pred:
                return make_attack_result(
                    row,"deepwordbug_like",detokenize(current_p),detokenize(current_h),
                    int(preds[best]),float(np.max(probs[best])),float(probs[best,original_pred]),
                    len(operations),total_words,True,"success",operations,
                )
    adv_p,adv_h=detokenize(current_p),detokenize(current_h)
    adv_probs,adv_pred=predict_single_pair(model,tokenizer,adv_p,adv_h,label)
    return make_attack_result(
        row,"deepwordbug_like",adv_p,adv_h,adv_pred,float(np.max(adv_probs)),
        float(adv_probs[original_pred]),len(operations),total_words,adv_pred!=original_pred,
        "success" if adv_pred!=original_pred else "budget_or_candidates_exhausted",operations,
    )


ATTACK_FUNCS={"textfooler_like":attack_textfooler_like,"deepwordbug_like":attack_deepwordbug_like}


def attack_result_no_change(row, attack, status):
    return make_attack_result(
        row, attack, row["premise"], row["hypothesis"], row["clean_prediction"],
        row["clean_confidence"], row["clean_confidence"], 0,
        len(word_positions(tokenize_words(row["premise"]))) + len(word_positions(tokenize_words(row["hypothesis"]))),
        False, status, [],
    )


def make_attack_result(row, attack, adv_premise, adv_hypothesis, adv_pred,
                       adv_conf, original_class_prob, num_changed, num_words,
                       success, status, operations):
    premise_changed=sum(1 for x in operations if x.get("field")=="premise")
    hypothesis_changed=sum(1 for x in operations if x.get("field")=="hypothesis")
    return {
        "attack_index":int(row["attack_index"]), "sample_index":int(row["sample_index"]),
        "label":int(row["label"]), "model_label":int(row["model_label"]),
        "original_premise":row["premise"], "original_hypothesis":row["hypothesis"],
        "adversarial_premise":adv_premise, "adversarial_hypothesis":adv_hypothesis,
        "clean_prediction":int(row["clean_prediction"]), "clean_confidence":float(row["clean_confidence"]),
        "adversarial_prediction_reference":int(adv_pred),
        "adversarial_confidence_reference":float(adv_conf),
        "original_class_probability_after_attack":float(original_class_prob),
        "attack":attack,"success":bool(success),"status":status,
        "num_changed_words":int(num_changed),"num_words":int(num_words),
        "premise_changed_words":int(premise_changed),"hypothesis_changed_words":int(hypothesis_changed),
        "change_rate":float(num_changed/num_words) if num_words else 0.0,
        "operations":operations,
        "reference_architecture":REFERENCE_ARCH,"reference_augmentation":REFERENCE_AUG,
        "reference_model_id":REFERENCE_MODEL_ID,"reference_checkpoint":str(REFERENCE_CHECKPOINT),
        "global_seed":GLOBAL_SEED,
    }


# ============================================================================
# Dataset generation
# ============================================================================

def attack_dataset_path(attack):
    return ADV_ROOT / attack / "validation_matched.jsonl"


def validate_existing_attack_dataset(path, num_samples, attack):
    if not path.exists():
        return False

    count = 0
    try:
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                rec = json.loads(line)
                if int(rec["attack_index"]) != i:
                    return False
                if rec["attack"] != attack:
                    return False
                for key in (
                    "sample_index",
                    "label",
                    "original_premise",
                    "original_hypothesis",
                    "adversarial_premise",
                    "adversarial_hypothesis",
                    "success",
                ):
                    if key not in rec:
                        return False
                count += 1
    except Exception:
        return False

    return count == num_samples


def generate_attack_dataset(
    reference_model,
    reference_tokenizer,
    selected_rows,
    attack,
    overwrite=False,
):
    path = attack_dataset_path(attack)
    num_samples = len(selected_rows)

    if (
        not overwrite
        and validate_existing_attack_dataset(
            path, num_samples, attack
        )
    ):
        print(f"REUSE: {path}")
        return summarize_attack_dataset(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.jsonl")

    success = 0
    changed = 0
    total_change_rate = 0.0

    with temp.open("w", encoding="utf-8") as f:
        for i, row in enumerate(selected_rows, start=1):
            result = ATTACK_FUNCS[attack](
                reference_model,
                reference_tokenizer,
                row,
            )

            f.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            success += int(result["success"])
            changed += int(
                (result["adversarial_premise"] != result["original_premise"]
                 or result["adversarial_hypothesis"] != result["original_hypothesis"])
            )
            total_change_rate += float(result["change_rate"])

            if (
                i <= 5
                or i % 25 == 0
                or i == num_samples
            ):
                print(
                    f"  [{attack}] {i}/{num_samples} "
                    f"success={success} "
                    f"ASR={success/i:.4f} "
                    f"changed={changed}"
                )

    temp.replace(path)

    summary = summarize_attack_dataset(path)
    print_attack_summary(summary)
    return summary


def summarize_attack_dataset(path):
    n = 0
    success = 0
    changed = 0
    total_change_rate = 0.0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            n += 1
            success += int(rec["success"])
            changed += int(
                (rec["adversarial_premise"] != rec["original_premise"]
                 or rec["adversarial_hypothesis"] != rec["original_hypothesis"])
            )
            total_change_rate += float(rec["change_rate"])

    return {
        "path": str(path),
        "n": n,
        "success": success,
        "attack_success_rate": (
            success / n if n else 0.0
        ),
        "changed": changed,
        "changed_rate": (
            changed / n if n else 0.0
        ),
        "mean_change_rate": (
            total_change_rate / n if n else 0.0
        ),
    }


def print_attack_summary(summary):
    print(
        f"DATASET: {summary['path']}\n"
        f"  n                  : {summary['n']}\n"
        f"  success            : {summary['success']}\n"
        f"  attack_success_rate: "
        f"{summary['attack_success_rate']:.4f}\n"
        f"  changed            : {summary['changed']}\n"
        f"  changed_rate       : {summary['changed_rate']:.4f}\n"
        f"  mean_change_rate   : "
        f"{summary['mean_change_rate']:.4f}"
    )


def write_manifest(num_samples, summaries):
    ADV_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "task": "mnli",
        "global_seed": GLOBAL_SEED,
        "num_samples_per_attack": num_samples,
        "eligibility": (
            "first N clean-correct examples under the fixed reference model"
        ),
        "reference_model": {
            "architecture": REFERENCE_ARCH,
            "augmentation": REFERENCE_AUG,
            "model_id": REFERENCE_MODEL_ID,
            "checkpoint": str(REFERENCE_CHECKPOINT),
        },
        "attacks": {
            "textfooler_like": {
                "type": "word-level synonym substitution",
                "max_change_rate": TEXTFOOLER_MAX_CHANGE_RATE,
                "implementation_note": (
                    "self-contained deterministic TextFooler-inspired attack; "
                    "not claimed as bit-for-bit TextAttack TextFooler"
                ),
            },
            "deepwordbug_like": {
                "type": "character-level edit attack",
                "max_change_rate": DEEPWORDBUG_MAX_CHANGE_RATE,
                "implementation_note": (
                    "self-contained deterministic DeepWordBug-inspired attack; "
                    "not claimed as bit-for-bit third-party implementation"
                ),
            },
        },
        "summaries": summaries,
    }

    with (ADV_ROOT / "manifest.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def generate_all_attack_datasets(
    num_samples,
    overwrite=False,
    only_attack=None,
):
    clean_rows = load_clean_rows()

    print(f"Clean rows : {len(clean_rows)}")
    print(
        f"Clean labels: "
        f"{sorted({row['label'] for row in clean_rows})}"
    )
    print(f"Reference : {REFERENCE_CHECKPOINT}")

    reference_model, reference_tokenizer, _ = load_mnli_model(
        REFERENCE_ARCH,
        REFERENCE_AUG,
        REFERENCE_MODEL_ID,
    )

    try:
        selected = select_clean_correct_rows(
            reference_model,
            reference_tokenizer,
            clean_rows,
            num_samples,
        )

        summaries = {}

        attacks = (
            [only_attack]
            if only_attack
            else list(ATTACKS)
        )

        for attack in attacks:
            print()
            print("=" * 80)
            print(f"GENERATING ATTACK: {attack}")
            print("=" * 80)

            summary = generate_attack_dataset(
                reference_model=reference_model,
                reference_tokenizer=reference_tokenizer,
                selected_rows=selected,
                attack=attack,
                overwrite=overwrite,
            )
            summaries[attack] = summary

        # Preserve summaries of an already-existing other attack when only one
        # attack is regenerated.
        for attack in ATTACKS:
            if attack not in summaries:
                p = attack_dataset_path(attack)
                if p.exists():
                    summaries[attack] = summarize_attack_dataset(p)

        write_manifest(num_samples, summaries)

    finally:
        del reference_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        attack: attack_dataset_path(attack)
        for attack in ATTACKS
        if attack_dataset_path(attack).exists()
    }


# ============================================================================
# Prediction caches
# ============================================================================

def discover_model_jobs():
    jobs = []
    for arch in ARCHITECTURES:
        for aug in AUGMENTATIONS:
            for model_id in MODEL_IDS:
                checkpoint = (
                    MODEL_ROOT
                    / arch
                    / aug
                    / model_id
                    / "final_model"
                )
                if not checkpoint.exists():
                    raise FileNotFoundError(
                        f"Missing final model: {checkpoint}"
                    )
                jobs.append(
                    {
                        "architecture": arch,
                        "augmentation": aug,
                        "model_id": model_id,
                        "checkpoint": checkpoint,
                    }
                )

    if len(jobs) != 12:
        raise RuntimeError(
            f"Expected 12 final MNLI models, found {len(jobs)}"
        )
    return jobs


def load_attack_rows(path):
    rows, metadata = [], []
    with path.open("r", encoding="utf-8") as f:
        for expected_idx, line in enumerate(f):
            rec=json.loads(line)
            if int(rec["attack_index"]) != expected_idx:
                raise ValueError(f"Noncanonical attack_index at row {expected_idx}")
            rows.append({
                "premise":rec["adversarial_premise"],
                "hypothesis":rec["adversarial_hypothesis"],
                "label":int(rec["label"]),
            })
            metadata.append(rec)
    return rows, metadata


def prediction_output(attack, job):
    return (
        PRED_ROOT
        / attack
        / job["architecture"]
        / job["augmentation"]
        / job["model_id"]
        / "final_model_predictions.npz"
    )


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
                "original_sample_indices",
                "attack_success_reference",
            }
            if not required.issubset(data.files):
                return False

            probs = np.asarray(data["probs"])
            preds = np.asarray(data["predictions"])
            labels = np.asarray(data["labels"])
            sample_indices = np.asarray(data["sample_indices"])

            if probs.ndim != 2 or probs.shape[0] != expected_n:
                return False
            if preds.shape != (expected_n,):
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


def save_prediction(
    path,
    probs,
    predictions,
    model_labels,
    metadata,
    attack,
    job,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f"{path.stem}.tmp.npz"

    source_labels = np.asarray(
        [int(x["label"]) for x in metadata],
        dtype=np.int64,
    )
    original_sample_indices = np.asarray(
        [int(x["sample_index"]) for x in metadata],
        dtype=np.int64,
    )
    success_ref = np.asarray(
        [bool(x["success"]) for x in metadata],
        dtype=np.bool_,
    )
    change_rates = np.asarray(
        [float(x["change_rate"]) for x in metadata],
        dtype=np.float32,
    )
    clean_predictions_ref = np.asarray(
        [int(x["clean_prediction"]) for x in metadata],
        dtype=np.int64,
    )
    adv_predictions_ref = np.asarray(
        [
            int(x["adversarial_prediction_reference"])
            for x in metadata
        ],
        dtype=np.int64,
    )

    accuracy = float(np.mean(predictions == model_labels))
    attack_success_rate_reference = float(np.mean(success_ref))

    np.savez_compressed(
        temp,
        probs=probs.astype(np.float32),
        predictions=predictions.astype(np.int64),
        labels=model_labels.astype(np.int64),
        source_labels=source_labels,
        accuracy=np.float32(accuracy),
        sample_indices=np.arange(
            len(predictions), dtype=np.int64
        ),
        original_sample_indices=original_sample_indices,
        attack_success_reference=success_ref,
        attack_success_rate_reference=np.float32(
            attack_success_rate_reference
        ),
        change_rates=change_rates,
        clean_predictions_reference=clean_predictions_ref,
        adversarial_predictions_reference=adv_predictions_ref,
        dataset=np.asarray("mnli"),
        source_split=np.asarray("validation_matched"),
        attack=np.asarray(attack),
        architecture=np.asarray(job["architecture"]),
        augmentation=np.asarray(job["augmentation"]),
        model_id=np.asarray(job["model_id"]),
        checkpoint=np.asarray("final_model"),
        model_path=np.asarray(str(job["checkpoint"])),
        reference_model_path=np.asarray(
            str(REFERENCE_CHECKPOINT)
        ),
        num_samples=np.int32(len(predictions)),
        global_seed=np.int64(GLOBAL_SEED),
    )

    temp.replace(path)
    return accuracy


def run_predictions(
    only_attack=None,
    overwrite=False,
):
    jobs = discover_model_jobs()

    attacks = (
        [only_attack]
        if only_attack
        else list(ATTACKS)
    )

    expected = len(attacks) * len(jobs)
    saved = 0
    skipped = 0
    failed = 0
    failures = []

    for attack_idx, attack in enumerate(attacks, start=1):
        dataset_path = attack_dataset_path(attack)

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Missing fixed adversarial dataset: {dataset_path}\n"
                "Run --stage generate first."
            )

        rows, metadata = load_attack_rows(dataset_path)
        n = len(rows)

        print()
        print("=" * 80)
        print(
            f"ATTACK {attack_idx}/{len(attacks)}: {attack} "
            f"(n={n})"
        )
        print("=" * 80)

        for job_idx, job in enumerate(jobs, start=1):
            output = prediction_output(attack, job)

            if not overwrite and cache_valid(output, n):
                print(
                    f"[SKIP {job_idx:02d}/12] "
                    f"{job['architecture']} / "
                    f"{job['augmentation']} / "
                    f"{job['model_id']}"
                )
                skipped += 1
                continue

            model = None
            try:
                print(
                    f">>> MODEL {job_idx:02d}/12: "
                    f"{job['architecture']} / "
                    f"{job['augmentation']} / "
                    f"{job['model_id']}"
                )

                model, tokenizer, _ = load_mnli_model(
                    job["architecture"],
                    job["augmentation"],
                    job["model_id"],
                )

                probs, predictions, labels = predict_rows(
                    model,
                    tokenizer,
                    rows,
                )

                accuracy = save_prediction(
                    path=output,
                    probs=probs,
                    predictions=predictions,
                    model_labels=labels,
                    metadata=metadata,
                    attack=attack,
                    job=job,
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
                        attack,
                        job["architecture"],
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
    print("RQ4 AG NEWS ADVERSARIAL PREDICTION FINISHED")
    print("=" * 80)
    print(f"Expected : {expected}")
    print(f"Saved    : {saved}")
    print(f"Skipped  : {skipped}")
    print(f"Failed   : {failed}")
    print(f"Root     : {PRED_ROOT}")

    if failures:
        print()
        print("Failures:")
        for failure in failures:
            print("  -", failure)

    if failed:
        raise RuntimeError(
            f"{failed} adversarial prediction jobs failed."
        )

    if saved + skipped != expected:
        raise RuntimeError(
            "Saved + skipped does not equal expected."
        )

    print("All selected adversarial prediction caches are present.")


# ============================================================================
# Safety restoration
# ============================================================================

def restore_clean_test_if_needed():
    # MNLI adversarial V1 never rewrites the source parquet.
    return


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("generate", "predict", "all"),
        default="all",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
    )
    parser.add_argument(
        "--only-attack",
        choices=ATTACKS,
        default=None,
    )
    parser.add_argument(
        "--overwrite-datasets",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite-predictions",
        action="store_true",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive.")

    restore_clean_test_if_needed()

    print()
    print("=" * 80)
    print("RQ4 NLP - MNLI FIXED ADVERSARIAL EXPERIMENT")
    print("=" * 80)
    print(f"Clean split      : {MNLI_CLEAN}")
    print(f"Adversarial root : {ADV_ROOT}")
    print(f"Prediction root  : {PRED_ROOT}")
    print(f"Model root       : {MODEL_ROOT}")
    print(f"Reference model  : {REFERENCE_CHECKPOINT}")
    print(f"Device           : {DEVICE}")
    print(f"Stage            : {args.stage}")
    print(f"Num samples      : {args.num_samples}")
    print(f"Attacks          : {ATTACKS}")
    print(f"Global seed      : {GLOBAL_SEED}")

    try:
        if args.stage in ("generate", "all"):
            generate_all_attack_datasets(
                num_samples=args.num_samples,
                overwrite=args.overwrite_datasets,
                only_attack=args.only_attack,
            )

        if args.stage in ("predict", "all"):
            run_predictions(
                only_attack=args.only_attack,
                overwrite=args.overwrite_predictions,
            )

    finally:
        restore_clean_test_if_needed()


if __name__ == "__main__":
    main()
