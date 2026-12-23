from project_paths import legacy_path, input_root, runtime_root
from pathlib import Path

MODEL_ROOT = Path(legacy_path('saved_models'))
PREDICTION_ROOT = Path(legacy_path('saved_predictions'))
PRF_ROOT = Path(legacy_path('saved_prfs'))

AUGMENTATIONS = ["aug1", "aug2"]
MODEL_IDS = ["model1", "model2", "model3"]

FUNCTION_EXPERIMENTS = [
    {"dataset": "agnews", "architecture": "lstm"},
    {"dataset": "agnews", "architecture": "gru"},
    {"dataset": "mnli", "architecture": "bert_base_uncased"},
    {"dataset": "mnli", "architecture": "albert_base_v2"},
]

DATASET_ARCHITECTURES = {
    "agnews": ["lstm", "gru"],
    "mnli": ["bert_base_uncased", "albert_base_v2"],
}

FINAL_CHECKPOINT = {
    "agnews": "final",
    "mnli": "final_model",
}

TRAINING_CHECKPOINTS = {
    ("agnews", "lstm"): ["snapshot_epoch_3", "snapshot_epoch_6", "snapshot_epoch_9"],
    ("agnews", "gru"): ["snapshot_epoch_3", "snapshot_epoch_6", "snapshot_epoch_9"],
    ("mnli", "bert_base_uncased"): ["epoch_1", "epoch_2"],
    ("mnli", "albert_base_v2"): ["epoch_1", "epoch_2"],
}

def checkpoint_model_path(dataset, architecture, augmentation, model_id, checkpoint):
    base = MODEL_ROOT / dataset / architecture / augmentation / model_id
    if dataset == "agnews":
        return base / f"{checkpoint}.pth"
    return base / checkpoint

def checkpoint_exists(path: Path, dataset: str):
    if dataset == "agnews":
        return path.is_file()
    if not path.is_dir():
        return False
    return (
        (path / "pytorch_model.bin").is_file()
        or (path / "model.safetensors").is_file()
    )

def prediction_path(dataset, architecture, augmentation, model_id, checkpoint):
    return (
        PREDICTION_ROOT / dataset / architecture / augmentation / model_id
        / f"{checkpoint}_predictions.npz"
    )

def prf_path(dataset, architecture, augmentation, model_id, checkpoint):
    return (
        PRF_ROOT / dataset / architecture / augmentation / model_id
        / f"{checkpoint}_prf.npz"
    )

def final_entry(dataset, architecture, augmentation, model_id, require_prediction=True):
    checkpoint = FINAL_CHECKPOINT[dataset]
    mp = checkpoint_model_path(dataset, architecture, augmentation, model_id, checkpoint)
    pp = prediction_path(dataset, architecture, augmentation, model_id, checkpoint)
    rp = prf_path(dataset, architecture, augmentation, model_id, checkpoint)

    missing = []
    if not checkpoint_exists(mp, dataset):
        missing.append(f"model={mp}")
    if require_prediction and not pp.is_file():
        missing.append(f"prediction={pp}")
    if not rp.is_file():
        missing.append(f"prf={rp}")
    if missing:
        print("[INFO] Skipping incomplete final model: " + " | ".join(missing))
        return None

    return {
        "dataset": dataset,
        "architecture": architecture,
        "augmentation": augmentation,
        "model": model_id,
        "checkpoint": checkpoint,
        "model_path": mp,
        "prediction_path": pp,
        "prf_path": rp,
    }

from itertools import combinations
from collections import defaultdict
import pandas as pd

SAVE_ROOT = Path(legacy_path('rq3'))
PAIR_SAVE_PATH = SAVE_ROOT / "function_extended_pairs.csv"

OUTPUT_COLUMNS = [
    "pair_id", "dataset", "architecture_A", "architecture_B",
    "model_A", "model_B", "augmentation_A", "augmentation_B",
    "checkpoint_A", "checkpoint_B", "same_architecture", "same_augmentation",
    "architecture_relation", "augmentation_relation", "pair_type",
    "model_path_A", "model_path_B", "prediction_path_A", "prediction_path_B",
    "prf_path_A", "prf_path_B",
]

def discover(dataset, architecture):
    entries = []
    for aug in AUGMENTATIONS:
        for model_id in MODEL_IDS:
            e = final_entry(dataset, architecture, aug, model_id, require_prediction=True)
            if e is not None:
                entries.append(e)
    return entries

def main():
    print("=" * 72)
    print("RQ3 NLP EXTENDED FUNCTION PAIR GENERATION")
    print("=" * 72)
    all_records = []

    for dataset, architectures in DATASET_ARCHITECTURES.items():
        pool = []
        for arch in architectures:
            found = discover(dataset, arch)
            pool.extend(found)
            print(f"{dataset} / {arch}: {len(found)} usable final models")

        records = []
        for i, (a, b) in enumerate(combinations(pool, 2), start=1):
            same_arch = a["architecture"] == b["architecture"]
            same_aug = a["augmentation"] == b["augmentation"]
            arch_rel = "same_arch" if same_arch else "cross_arch"
            aug_rel = "within_aug" if same_aug else "between_aug"
            records.append({
                "pair_id": f"{dataset}_{i:04d}",
                "dataset": dataset,
                "architecture_A": a["architecture"], "architecture_B": b["architecture"],
                "model_A": a["model"], "model_B": b["model"],
                "augmentation_A": a["augmentation"], "augmentation_B": b["augmentation"],
                "checkpoint_A": a["checkpoint"], "checkpoint_B": b["checkpoint"],
                "same_architecture": same_arch, "same_augmentation": same_aug,
                "architecture_relation": arch_rel, "augmentation_relation": aug_rel,
                "pair_type": f"{arch_rel}_{aug_rel}",
                "model_path_A": str(a["model_path"]), "model_path_B": str(b["model_path"]),
                "prediction_path_A": str(a["prediction_path"]), "prediction_path_B": str(b["prediction_path"]),
                "prf_path_A": str(a["prf_path"]), "prf_path_B": str(b["prf_path"]),
            })
        all_records.extend(records)
        counts = defaultdict(int)
        for r in records:
            counts[r["pair_type"]] += 1
        print(f"\n{dataset}: usable models={len(pool)}, total pairs={len(records)}")
        for t in ["same_arch_within_aug", "same_arch_between_aug",
                  "cross_arch_within_aug", "cross_arch_between_aug"]:
            print(f"  {t}: {counts[t]}")

    df = pd.DataFrame(all_records, columns=OUTPUT_COLUMNS)
    if not df.empty:
        if df["pair_id"].duplicated().any():
            raise RuntimeError("Duplicate pair IDs detected.")
        if (df["model_path_A"] == df["model_path_B"]).any():
            raise RuntimeError("Self-pairs detected.")
        for row in df.itertuples(index=False):
            expected = FINAL_CHECKPOINT[row.dataset]
            if row.checkpoint_A != expected or row.checkpoint_B != expected:
                raise RuntimeError(f"Non-final checkpoint in {row.pair_id}")

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(PAIR_SAVE_PATH, index=False)

    print("\n" + "=" * 72)
    print(f"Total pairs : {len(df)}")
    print(f"Saved to    : {PAIR_SAVE_PATH}")
    if not df.empty:
        print("\nCounts by dataset / pair type:")
        print(df.groupby(["dataset", "pair_type"]).size().to_string())
    print("=" * 72)

if __name__ == "__main__":
    main()
