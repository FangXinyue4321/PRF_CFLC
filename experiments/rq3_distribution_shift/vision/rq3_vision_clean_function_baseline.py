#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconstruct the five clean functional distances for the EXACT RQ3/RQ4
corruption model-pair universe. CPU only. No model loading or GPU required.

Reuses the functional metric implementations from
experiments/rq4_corruption_function_analysis.py to avoid metric drift.
"""
from project_paths import legacy_path, input_root, runtime_root
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

METRICS = [
    'accuracy_difference', 'correctness_disagreement',
    'hard_prediction_disagreement', 'confusion_js_divergence', 'js_divergence'
]
DATASETS = {'cifar10': 153, 'cifar100': 153, 'tinyimagenet': 66}
FIELDS = ['dataset', 'architecture_A', 'architecture_B', 'model_A', 'model_B',
          'augmentation_A', 'augmentation_B', 'checkpoint_A', 'checkpoint_B']


def cache_path(root, row, side):
    return (root / str(row['dataset']) / str(row[f'architecture_{side}']) /
            str(row[f'augmentation_{side}']) / str(row[f'model_{side}']) /
            (str(row[f'checkpoint_{side}']) + '_predictions.npz'))


def load_cache(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing clean cache: {path}')
    with np.load(path, allow_pickle=False) as f:
        for key in ('probs', 'predictions', 'labels', 'accuracy'):
            if key not in f.files:
                raise KeyError(f'{path} lacks {key}')
        probs = np.array(f['probs'], dtype=np.float64)
        pred = np.array(f['predictions']).reshape(-1)
        labels = np.array(f['labels']).reshape(-1)
        acc = float(np.asarray(f['accuracy']).reshape(-1)[0])
    if probs.ndim != 2 or len(pred) != len(labels) or len(pred) != len(probs):
        raise ValueError(f'Inconsistent cache arrays: {path}')
    if not np.isfinite(probs).all():
        raise ValueError(f'Nonfinite probabilities: {path}')
    if not np.isclose(acc, np.mean(pred == labels), atol=1e-5):
        raise ValueError(f'Accuracy disagrees with predictions/labels: {path}')
    return dict(probs=probs, predictions=pred, labels=labels, accuracy=acc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', default=legacy_path('rq3/function_extended_pairs.csv'))
    parser.add_argument('--cache-root', default=legacy_path('saved_predictions'))
    parser.add_argument('--output-dir', default=legacy_path('rq4/clean_function_vision'))
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))
    try:
        import rq4_corruption_function_analysis as m
    except ImportError as exc:
        raise SystemExit('Place this script beside rq4_corruption_function_analysis.py in experiments/') from exc

    pairs = pd.read_csv(args.pairs)
    pairs = pairs[pairs['dataset'].isin(DATASETS)].copy()
    required = ['pair_id', *FIELDS, 'same_architecture']
    missing = set(required) - set(pairs.columns)
    if missing:
        raise ValueError(f'Pair manifest missing fields: {sorted(missing)}')
    if pairs['pair_id'].duplicated().any():
        raise ValueError('Duplicate pair IDs in manifest')
    for ds, expected in DATASETS.items():
        n = int((pairs['dataset'] == ds).sum())
        if n != expected:
            raise ValueError(f'{ds}: expected {expected} pairs, found {n}. Wrong pair manifest?')

    root = Path(args.cache_root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cached = {}
    rows = []
    for i, (_, r) in enumerate(pairs.iterrows(), 1):
        paths = [cache_path(root, r, side) for side in ('A', 'B')]
        loaded = []
        for path in paths:
            if path not in cached:
                cached[path] = load_cache(path)
            loaded.append(cached[path])
        a, b = loaded
        m.validate_prediction_pair(a, b, *paths)
        metrics = dict(
            accuracy_difference=m.compute_accuracy_difference(a['accuracy'], b['accuracy']),
            correctness_disagreement=m.compute_correctness_disagreement(a['predictions'], b['predictions'], a['labels']),
            hard_prediction_disagreement=m.compute_hard_prediction_disagreement(a['predictions'], b['predictions']),
            confusion_js_divergence=m.compute_confusion_js_divergence(a['labels'], a['predictions'], b['predictions'], a['probs'].shape[1]),
            js_divergence=m.compute_js_divergence(a['probs'], b['probs']),
        )
        if not all(np.isfinite(v) for v in metrics.values()):
            raise ValueError(f'Nonfinite metrics: {r["pair_id"]}')
        record = {k: r[k] for k in required}
        record.update(metrics)
        record['accuracy_A'] = a['accuracy']
        record['accuracy_B'] = b['accuracy']
        record['prediction_path_A'] = str(paths[0])
        record['prediction_path_B'] = str(paths[1])
        rows.append(record)
        if i % 40 == 0 or i == len(pairs):
            print(f'Processed {i}/{len(pairs)} pairs, loaded {len(cached)} unique caches', flush=True)
    result = pd.DataFrame(rows)
    result = result[['pair_id', *FIELDS, 'same_architecture', 'accuracy_A', 'accuracy_B',
                     *METRICS, 'prediction_path_A', 'prediction_path_B']]
    csv_path = out / 'vision_clean_pair_metrics.csv'
    xlsx_path = out / 'vision_clean_pair_metrics.xlsx'
    result.to_csv(csv_path, index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(xlsx_path) as writer:
        result.to_excel(writer, sheet_name='clean_pair_metrics', index=False)
        result.groupby(['dataset', 'same_architecture'], dropna=False)[METRICS].agg(['mean', 'median']).to_excel(writer, sheet_name='diagnostic_summary')
    print('\nSUCCESS: all clean pair metrics computed')
    print('CSV :', csv_path)
    print('XLSX:', xlsx_path)
    print('Pairs per dataset:', result.groupby('dataset').size().to_dict())


if __name__ == '__main__':
    main()
