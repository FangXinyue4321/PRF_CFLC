#!/usr/bin/env python3
"""Normalize ANLI prediction caches into shared semantic class order, without modifying originals.

IMPORTANT: Generic LABEL_0/1/2 model configs do not establish output semantics.
For these models provide an independently verified mapping JSON. By default this
script audits and refuses to guess.
"""
from project_paths import legacy_path, input_root, runtime_root
import argparse
import json
from pathlib import Path
import numpy as np

SOURCE = Path(legacy_path('saved_predictions/rq4_ood/anli'))
TARGET = Path(legacy_path('saved_predictions/rq4_ood_anli_normalized/anli'))
MODEL_ROOT = Path(legacy_path('saved_models/mnli'))
LABELS = ('contradiction', 'neutral', 'entailment')
EXPECTED = {'r1': 1000, 'r2': 1000, 'r3': 1200}
ARCHS = ('bert_base_uncased', 'albert_base_v2')
AUGS = ('aug1', 'aug2')
MODELS = ('model1', 'model2', 'model3')


def parse_mapping(obj, context):
    if not isinstance(obj, dict):
        raise ValueError(f'{context}: mapping must be JSON object')
    if set(obj.keys()) == set(LABELS):
        mapping = {str(k): int(v) for k, v in obj.items()}
    elif set(obj.keys()) == {'0', '1', '2'}:
        mapping = {str(v).lower(): int(k) for k, v in obj.items()}
    else:
        raise ValueError(f'{context}: mapping must be semantic-name->index or index->semantic-name: {obj}')
    if set(mapping) != set(LABELS) or set(mapping.values()) != {0, 1, 2}:
        raise ValueError(f'{context}: not a valid 3-class mapping: {mapping}')
    return mapping


def config_mapping(path):
    if not path.exists():
        return None
    with path.open(encoding='utf-8') as f:
        cfg = json.load(f)
    label2id = cfg.get('label2id', {})
    if set(str(k).lower() for k in label2id) == set(LABELS):
        return parse_mapping({str(k).lower(): v for k, v in label2id.items()}, str(path))
    id2label = cfg.get('id2label', {})
    if set(str(v).lower() for v in id2label.values()) == set(LABELS):
        return parse_mapping({str(k): str(v).lower() for k, v in id2label.items()}, str(path))
    return None


def read_scalar(z, key):
    return str(np.asarray(z[key]).item()) if key in z.files else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mapping-json', type=Path, help='Independently verified model output mappings for generic configs')
    p.add_argument('--write', action='store_true', help='Write normalized caches after ALL checks pass')
    p.add_argument('--overwrite', action='store_true', help='Overwrite files in normalized directory only')
    p.add_argument('--source-root', type=Path, default=SOURCE)
    p.add_argument('--target-root', type=Path, default=TARGET)
    args = p.parse_args()
    overrides = {}
    if args.mapping_json:
        with args.mapping_json.open(encoding='utf-8') as f:
            overrides = json.load(f)
        if not isinstance(overrides, dict):
            raise ValueError('Mapping JSON must be a dictionary of relative model paths to label mappings')
    tasks = []
    issues = []
    for rnd, n in EXPECTED.items():
        reference_indices = None
        reference_raw_labels = None
        for arch in ARCHS:
            for aug in AUGS:
                for model in MODELS:
                    rel_model = f'{arch}/{aug}/{model}'
                    relative = Path(rnd) / arch / aug / model / 'final_model_predictions.npz'
                    source = args.source_root / relative
                    if not source.is_file():
                        issues.append(f'MISSING: {source}')
                        continue
                    model_cfg = MODEL_ROOT / rel_model / 'final_model/config.json'
                    cfg_map = config_mapping(model_cfg)
                    override = parse_mapping(overrides[rel_model], rel_model) if rel_model in overrides else None
                    if cfg_map is not None and override is not None and cfg_map != override:
                        issues.append(f'CONFLICT {rel_model}: config={cfg_map} override={override}')
                        continue
                    native_map = override or cfg_map
                    if native_map is None:
                        issues.append(f'UNVERIFIED OUTPUT ORDER: {rel_model}; generic/missing config, supply --mapping-json')
                        continue
                    try:
                        with np.load(source, allow_pickle=False) as z:
                            keys = z.files
                            required = {'probs', 'predictions', 'labels', 'accuracy', 'sample_indices', 'raw_label_mapping'}
                            if required - set(keys):
                                raise ValueError(f'missing {required - set(keys)}')
                            probs = np.asarray(z['probs'])
                            pred = np.asarray(z['predictions'])
                            y = np.asarray(z['labels'])
                            ids = np.asarray(z['sample_indices'])
                            if probs.shape != (n, 3) or pred.shape != (n,) or y.shape != (n,) or ids.shape != (n,):
                                raise ValueError(f'invalid shapes: {probs.shape}, {pred.shape}, {y.shape}, {ids.shape}')
                            if len(np.unique(ids)) != n:
                                raise ValueError('duplicate sample indices')
                            if not np.array_equal(probs.argmax(axis=1), pred):
                                raise ValueError('argmax(probs) != predictions')
                            if not np.isclose(float(z['accuracy']), np.mean(pred == y), atol=1e-6):
                                raise ValueError('stored accuracy inconsistent')
                            if not np.isfinite(probs).all() or (probs < -1e-7).any() or not np.allclose(probs.sum(axis=1), 1, atol=2e-3):
                                raise ValueError('invalid probabilities')
                            raw_map = parse_mapping(json.loads(read_scalar(z, 'raw_label_mapping')), 'raw_label_mapping')
                            stored_map = parse_mapping(json.loads(read_scalar(z, 'label_mapping')), 'label_mapping') if 'label_mapping' in keys else None
                            # Confirm that saved labels correspond to the original ANLI raw labels mapped to model-native ids.
                            # We reconstruct raw labels via stored_map, then convert to fixed canonical order.
                            if stored_map is None:
                                raise ValueError('missing stored label_mapping')
                            inverse_stored = {v: k for k, v in stored_map.items()}
                            if set(np.unique(y)) - set(inverse_stored):
                                raise ValueError('stored labels outside stored mapping')
                            raw_semantics = np.array([inverse_stored[int(v)] for v in y])
                            canonical_labels = np.array([LABELS.index(s) for s in raw_semantics], dtype=np.int64)
                            # If original ANLI dataset index->semantic mapping is recorded, verify that
                            # reconstructed semantic labels are internally consistent across all caches.
                            if reference_indices is None:
                                reference_indices = ids.copy()
                                reference_raw_labels = canonical_labels.copy()
                            elif not np.array_equal(reference_indices, ids) or not np.array_equal(reference_raw_labels, canonical_labels):
                                raise ValueError('raw sample indices or semantic labels differ from round reference')
                            # Original columns use native output ids; convert columns to canonical semantic order.
                            col_order = [native_map[name] for name in LABELS]
                            norm_probs = probs[:, col_order]
                            norm_pred = norm_probs.argmax(axis=1).astype(np.int64)
                            norm_acc = float(np.mean(norm_pred == canonical_labels))
                            tasks.append((source, args.target_root / relative, canonical_labels, norm_probs, norm_pred, norm_acc,
                                          native_map, stored_map, raw_map))
                            print(f'OK {rnd:2s} {rel_model:40s} native={native_map} stored={stored_map} acc_old={float(z["accuracy"]):.3f} acc_new={norm_acc:.3f}')
                    except Exception as e:
                        issues.append(f'INVALID {source}: {e}')
    print(f'\nAUDIT: valid={len(tasks)}/36, issues={len(issues)}')
    for msg in issues:
        print('  ' + msg)
    if issues:
        raise SystemExit('STOP: fix mapping or cache issues before writing; originals unchanged.')
    if not args.write:
        print('DRY RUN COMPLETE. Add --write to save normalized caches; originals unchanged.')
        return
    existing = [str(dst) for _, dst, *_ in tasks if dst.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f'STOP: {len(existing)} target files already exist. Use --overwrite only if intended.')
    for src, dst, labels, probs, predictions, accuracy, native_map, stored_map, raw_map in tasks:
        with np.load(src, allow_pickle=False) as z:
            payload = {k: np.asarray(z[k]) for k in z.files}
        payload.update(probs=probs, predictions=predictions, labels=labels, accuracy=np.float64(accuracy),
                       label_mapping=np.array(json.dumps({k: i for i, k in enumerate(LABELS)})),
                       label_mapping_source=np.array('normalized_verified_model_output'),
                       original_model_output_mapping=np.array(json.dumps(native_map, sort_keys=True)),
                       original_stored_label_mapping=np.array(json.dumps(stored_map, sort_keys=True)),
                       normalization_source=np.array(str(src)))
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **payload)
    print(f'DONE: wrote {len(tasks)} normalized caches to {args.target_root}; original files untouched.')


if __name__ == '__main__':
    main()
