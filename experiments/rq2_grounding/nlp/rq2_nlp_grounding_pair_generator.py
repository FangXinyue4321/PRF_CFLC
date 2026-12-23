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

from itertools import combinations, product
import pandas as pd

SAVE_ROOT = Path(legacy_path('rq2'))
PAIR_SAVE_PATH = SAVE_ROOT / "grounding_pairs.csv"

OUTPUT_COLUMNS = [
    "pair_id", "experiment", "dataset",
    "architecture_A", "architecture_B",
    "augmentation_A", "augmentation_B",
    "model_A", "model_B",
    "checkpoint_A", "checkpoint_B",
    "corruption_A", "corruption_B",
    "comparison", "pair_type",
    "prf_path_A", "prf_path_B",
]

def rec(pair_id, experiment, dataset, arch_a, arch_b, aug_a, aug_b,
        model_a, model_b, ckpt_a, ckpt_b, corr_a, corr_b,
        comparison, pair_type, path_a, path_b):
    return {
        "pair_id": pair_id, "experiment": experiment, "dataset": dataset,
        "architecture_A": arch_a, "architecture_B": arch_b,
        "augmentation_A": aug_a, "augmentation_B": aug_b,
        "model_A": model_a, "model_B": model_b,
        "checkpoint_A": ckpt_a, "checkpoint_B": ckpt_b,
        "corruption_A": corr_a, "corruption_B": corr_b,
        "comparison": comparison, "pair_type": pair_type,
        "prf_path_A": str(path_a), "prf_path_B": str(path_b),
    }

def normal_group(dataset, architecture, augmentation):
    out = []
    for model_id in MODEL_IDS:
        entry = final_entry(dataset, architecture, augmentation, model_id, require_prediction=False)
        if entry is not None:
            out.append(entry)
    return out

def discover_corrupt_prfs(dataset, architecture, level):
    root = PRF_ROOT / dataset / architecture / "aug1" / "corrupt" / str(level)
    if not root.is_dir():
        print(f"[INFO] No corrupt PRF directory; skipping: {root}")
        return []
    return sorted(root.rglob("*_prf.npz"))

def corrupt_name(path):
    name = path.name
    return name[:-8] if name.endswith("_prf.npz") else path.stem

def generate_augmentation_pairs():
    out, n = [], 1
    for dataset, architectures in DATASET_ARCHITECTURES.items():
        for architecture in architectures:
            groups = {aug: normal_group(dataset, architecture, aug) for aug in AUGMENTATIONS}
            for aug in AUGMENTATIONS:
                for a, b in combinations(groups[aug], 2):
                    out.append(rec(
                        f"augmentation_{n:04d}", "augmentation", dataset,
                        architecture, architecture, aug, aug,
                        a["model"], b["model"], a["checkpoint"], b["checkpoint"],
                        "normal", "normal", f"within_{aug}", "within",
                        a["prf_path"], b["prf_path"]))
                    n += 1
            for a, b in product(groups["aug1"], groups["aug2"]):
                out.append(rec(
                    f"augmentation_{n:04d}", "augmentation", dataset,
                    architecture, architecture, "aug1", "aug2",
                    a["model"], b["model"], a["checkpoint"], b["checkpoint"],
                    "normal", "normal", "between_aug1_aug2", "between",
                    a["prf_path"], b["prf_path"]))
                n += 1
    return out

def generate_training_epoch_pairs():
    out, n = [], 1
    for (dataset, architecture), checkpoints in TRAINING_CHECKPOINTS.items():
        for aug in AUGMENTATIONS:
            for model_id in MODEL_IDS:
                final_ckpt = FINAL_CHECKPOINT[dataset]
                final_rp = prf_path(dataset, architecture, aug, model_id, final_ckpt)
                final_mp = checkpoint_model_path(dataset, architecture, aug, model_id, final_ckpt)
                if not checkpoint_exists(final_mp, dataset) or not final_rp.is_file():
                    print(f"[INFO] Missing final checkpoint/cache; skipping chain: {final_mp}")
                    continue
                for checkpoint in checkpoints:
                    # MNLI epoch_3 is intentionally absent from TRAINING_CHECKPOINTS:
                    # epoch_3 and final_model represent the same final training state.
                    snap_mp = checkpoint_model_path(dataset, architecture, aug, model_id, checkpoint)
                    snap_rp = prf_path(dataset, architecture, aug, model_id, checkpoint)
                    if not checkpoint_exists(snap_mp, dataset) or not snap_rp.is_file():
                        print(f"[INFO] Missing snapshot checkpoint/cache; skipping: {snap_mp}")
                        continue
                    out.append(rec(
                        f"training_epoch_{n:04d}", "training_epoch", dataset,
                        architecture, architecture, aug, aug,
                        model_id, model_id, checkpoint, final_ckpt,
                        "normal", "normal", f"{checkpoint}_vs_{final_ckpt}", "matched",
                        snap_rp, final_rp))
                    n += 1
    return out

def generate_label_corruption_pairs():
    out, n = [], 1
    for dataset, architectures in DATASET_ARCHITECTURES.items():
        for architecture in architectures:
            normal = normal_group(dataset, architecture, "aug1")
            for a, b in combinations(normal, 2):
                out.append(rec(
                    f"label_corruption_{n:04d}", "label_corruption", dataset,
                    architecture, architecture, "aug1", "aug1",
                    a["model"], b["model"], a["checkpoint"], b["checkpoint"],
                    "normal", "normal", "normal_vs_normal", "within",
                    a["prf_path"], b["prf_path"]))
                n += 1

            # The directory listing confirms corrupt training folders exist under saved_models,
            # but only generate corrupt pairs when corresponding PRF caches actually exist.
            for level in (25, 50, 75):
                corrupt = discover_corrupt_prfs(dataset, architecture, level)
                for cp, nm in product(corrupt, normal):
                    cname = corrupt_name(cp)
                    out.append(rec(
                        f"label_corruption_{n:04d}", "label_corruption", dataset,
                        architecture, architecture, "aug1", "aug1",
                        cname, nm["model"], cname, nm["checkpoint"],
                        f"{level}%", "normal", f"corrupt{level}_vs_normal", "between",
                        cp, nm["prf_path"]))
                    n += 1
    return out

def generate_architecture_pairs():
    out, n = [], 1
    aug = "aug1"
    for dataset, architectures in DATASET_ARCHITECTURES.items():
        groups = {arch: normal_group(dataset, arch, aug) for arch in architectures}
        for arch in architectures:
            for a, b in combinations(groups[arch], 2):
                out.append(rec(
                    f"architecture_{n:04d}", "architecture", dataset,
                    arch, arch, aug, aug, a["model"], b["model"],
                    a["checkpoint"], b["checkpoint"], "normal", "normal",
                    f"within_{arch}", "within", a["prf_path"], b["prf_path"]))
                n += 1
        for arch_a, arch_b in combinations(architectures, 2):
            for a, b in product(groups[arch_a], groups[arch_b]):
                out.append(rec(
                    f"architecture_{n:04d}", "architecture", dataset,
                    arch_a, arch_b, aug, aug, a["model"], b["model"],
                    a["checkpoint"], b["checkpoint"], "normal", "normal",
                    f"between_{arch_a}_{arch_b}", "between",
                    a["prf_path"], b["prf_path"]))
                n += 1
    return out

def main():
    print("=" * 80)
    print("RQ2 NLP GROUNDING PAIR GENERATION")
    print("=" * 80)
    all_records = []
    for name, fn in [
        ("augmentation", generate_augmentation_pairs),
        ("training_epoch", generate_training_epoch_pairs),
        ("label_corruption", generate_label_corruption_pairs),
        ("architecture", generate_architecture_pairs),
    ]:
        print(f"\nGenerating experiment: {name}")
        records = fn()
        print(f"Generated pairs: {len(records)}")
        all_records.extend(records)

    df = pd.DataFrame(all_records, columns=OUTPUT_COLUMNS)
    if not df.empty:
        if df["pair_id"].duplicated().any():
            raise RuntimeError("Duplicate pair IDs detected.")
        if (df["prf_path_A"] == df["prf_path_B"]).any():
            raise RuntimeError("Self-pairs detected.")
        if ((df["dataset"] == "mnli") &
            ((df["checkpoint_A"] == "epoch_3") | (df["checkpoint_B"] == "epoch_3"))).any():
            raise RuntimeError("MNLI epoch_3 unexpectedly entered grounding pairs.")

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(PAIR_SAVE_PATH, index=False)

    print("\n" + "=" * 80)
    print(f"Total pairs : {len(df)}")
    print(f"Saved to    : {PAIR_SAVE_PATH}")
    if not df.empty:
        print("\nCounts by experiment:")
        print(df["experiment"].value_counts().to_string())
        print("\nCounts by dataset / experiment:")
        print(df.groupby(["dataset", "experiment"]).size().to_string())
    print("=" * 80)

if __name__ == "__main__":
    main()
