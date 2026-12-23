from project_paths import legacy_path, input_root, runtime_root
from itertools import combinations, product
from pathlib import Path
import pandas as pd

from configs.grounding_config import (
    MODEL_IDS, FINAL_CHECKPOINT, AUGMENTATIONS,
    AUGMENTATION_EXPERIMENTS, TRAINING_EPOCH_EXPERIMENTS,
    LABEL_CORRUPTION_EXPERIMENTS, CORRUPTION_LEVELS,
    ARCHITECTURE_EXPERIMENTS, ARCHITECTURE_AUGMENTATION,
)

PRF_ROOT = Path(legacy_path('saved_prfs'))
SAVE_ROOT = Path(legacy_path('rq2'))
PAIR_SAVE_PATH = SAVE_ROOT / 'grounding_pairs.csv'

OUTPUT_COLUMNS = [
    'pair_id', 'experiment', 'dataset',
    'architecture_A', 'architecture_B',
    'augmentation_A', 'augmentation_B',
    'model_A', 'model_B',
    'checkpoint_A', 'checkpoint_B',
    'corruption_A', 'corruption_B',
    'comparison', 'pair_type',
    'prf_path_A', 'prf_path_B',
]


def normal_prf_path(dataset, architecture, augmentation, model_id, checkpoint):
    return PRF_ROOT / dataset / architecture / augmentation / model_id / f'{checkpoint}_prf.npz'


def existing_normal_models(dataset, architecture, augmentation):
    entries = []
    for model_id in MODEL_IDS:
        path = normal_prf_path(dataset, architecture, augmentation, model_id, FINAL_CHECKPOINT)
        if path.is_file():
            entries.append({'model_id': model_id, 'path': path})
        else:
            print(f'[INFO] Missing PRF; skipping: {path}')
    return entries


def corrupt_prf_files(dataset, architecture, level):
    root = PRF_ROOT / dataset / architecture / 'aug1' / 'corrupt' / str(level)
    if not root.is_dir():
        print(f'[INFO] Missing corruption folder; skipping: {root}')
        return []
    return sorted(root.rglob('*_prf.npz'))


def strip_prf_name(path):
    name = path.name
    return name[:-8] if name.endswith('_prf.npz') else path.stem


def rec(pair_id, experiment, dataset, arch_a, arch_b, aug_a, aug_b,
        model_a, model_b, ckpt_a, ckpt_b, corr_a, corr_b,
        comparison, pair_type, path_a, path_b):
    return {
        'pair_id': pair_id,
        'experiment': experiment,
        'dataset': dataset,
        'architecture_A': arch_a,
        'architecture_B': arch_b,
        'augmentation_A': aug_a,
        'augmentation_B': aug_b,
        'model_A': model_a,
        'model_B': model_b,
        'checkpoint_A': ckpt_a,
        'checkpoint_B': ckpt_b,
        'corruption_A': corr_a,
        'corruption_B': corr_b,
        'comparison': comparison,
        'pair_type': pair_type,
        'prf_path_A': str(path_a),
        'prf_path_B': str(path_b),
    }


def generate_augmentation_pairs():
    out, n = [], 1
    for exp in AUGMENTATION_EXPERIMENTS:
        ds, arch = exp['dataset'], exp['architecture']
        groups = {aug: existing_normal_models(ds, arch, aug) for aug in AUGMENTATIONS}
        for aug in AUGMENTATIONS:
            for a, b in combinations(groups[aug], 2):
                out.append(rec(f'augmentation_{n:04d}', 'augmentation', ds, arch, arch,
                               aug, aug, a['model_id'], b['model_id'], FINAL_CHECKPOINT, FINAL_CHECKPOINT,
                               'normal', 'normal', f'within_{aug}', 'within', a['path'], b['path']))
                n += 1
        if len(AUGMENTATIONS) >= 2:
            a1, a2 = AUGMENTATIONS[:2]
            for a, b in product(groups[a1], groups[a2]):
                out.append(rec(f'augmentation_{n:04d}', 'augmentation', ds, arch, arch,
                               a1, a2, a['model_id'], b['model_id'], FINAL_CHECKPOINT, FINAL_CHECKPOINT,
                               'normal', 'normal', f'between_{a1}_{a2}', 'between', a['path'], b['path']))
                n += 1
    return out


def generate_training_epoch_pairs():
    out, n = [], 1
    for exp in TRAINING_EPOCH_EXPERIMENTS:
        ds, arch = exp['dataset'], exp['architecture']
        for aug in AUGMENTATIONS:
            for model_id in MODEL_IDS:
                final_path = normal_prf_path(ds, arch, aug, model_id, FINAL_CHECKPOINT)
                if not final_path.is_file():
                    print(f'[INFO] Missing final PRF; skip chain: {final_path}')
                    continue
                for epoch in map(str, exp['epochs']):
                    snap = normal_prf_path(ds, arch, aug, model_id, epoch)
                    if not snap.is_file():
                        print(f'[INFO] Missing snapshot PRF; skipping: {snap}')
                        continue
                    out.append(rec(f'training_epoch_{n:04d}', 'training_epoch', ds, arch, arch,
                                   aug, aug, model_id, model_id, epoch, FINAL_CHECKPOINT,
                                   'normal', 'normal', f'epoch{epoch}_vs_final', 'matched', snap, final_path))
                    n += 1
    return out


def generate_label_corruption_pairs():
    out, n = [], 1
    for exp in LABEL_CORRUPTION_EXPERIMENTS:
        ds, arch = exp['dataset'], exp['architecture']
        normal = existing_normal_models(ds, arch, 'aug1')
        for a, b in combinations(normal, 2):
            out.append(rec(f'label_corruption_{n:04d}', 'label_corruption', ds, arch, arch,
                           'aug1', 'aug1', a['model_id'], b['model_id'], FINAL_CHECKPOINT, FINAL_CHECKPOINT,
                           'normal', 'normal', 'normal_vs_normal', 'within', a['path'], b['path']))
            n += 1
        for level in CORRUPTION_LEVELS:
            corrupt = corrupt_prf_files(ds, arch, level)
            for cp, nm in product(corrupt, normal):
                cname = strip_prf_name(cp)
                out.append(rec(f'label_corruption_{n:04d}', 'label_corruption', ds, arch, arch,
                               'aug1', 'aug1', cname, nm['model_id'], cname, FINAL_CHECKPOINT,
                               f'{level}%', 'normal', f'corrupt{level}_vs_normal', 'between', cp, nm['path']))
                n += 1
    return out


def generate_architecture_pairs():
    out, n = [], 1
    aug = ARCHITECTURE_AUGMENTATION
    for exp in ARCHITECTURE_EXPERIMENTS:
        ds = exp['dataset']
        arches = exp['architectures']
        groups = {arch: existing_normal_models(ds, arch, aug) for arch in arches}
        for arch in arches:
            for a, b in combinations(groups[arch], 2):
                out.append(rec(f'architecture_{n:04d}', 'architecture', ds, arch, arch,
                               aug, aug, a['model_id'], b['model_id'], FINAL_CHECKPOINT, FINAL_CHECKPOINT,
                               'normal', 'normal', f'within_{arch}', 'within', a['path'], b['path']))
                n += 1
        for arch_a, arch_b in combinations(arches, 2):
            for a, b in product(groups[arch_a], groups[arch_b]):
                out.append(rec(f'architecture_{n:04d}', 'architecture', ds, arch_a, arch_b,
                               aug, aug, a['model_id'], b['model_id'], FINAL_CHECKPOINT, FINAL_CHECKPOINT,
                               'normal', 'normal', f'between_{arch_a}_{arch_b}', 'between', a['path'], b['path']))
                n += 1
    return out


def main():
    print('=' * 80)
    print('RQ2 GROUNDING PAIR GENERATION')
    print('=' * 80)

    all_records = []
    generators = [
        ('augmentation', generate_augmentation_pairs),
        ('training_epoch', generate_training_epoch_pairs),
        ('label_corruption', generate_label_corruption_pairs),
        ('architecture', generate_architecture_pairs),
    ]

    for name, fn in generators:
        print()
        print(f'Generating experiment: {name}')
        records = fn()
        print(f'Generated pairs: {len(records)}')
        all_records.extend(records)

    df = pd.DataFrame(all_records, columns=OUTPUT_COLUMNS)
    if not df.empty:
        if df['pair_id'].duplicated().any():
            raise RuntimeError('Duplicate pair IDs detected.')
        if (df['prf_path_A'] == df['prf_path_B']).any():
            raise RuntimeError('Self-pairs detected.')

    SAVE_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(PAIR_SAVE_PATH, index=False)

    print()
    print('=' * 80)
    print(f'Total pairs : {len(df)}')
    print(f'Saved to    : {PAIR_SAVE_PATH}')
    if not df.empty:
        for name in df['experiment'].drop_duplicates():
            print(f"  {name}: {(df['experiment'] == name).sum()}")
    print('=' * 80)


if __name__ == '__main__':
    main()
