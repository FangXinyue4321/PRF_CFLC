#!/usr/bin/env python3
"""Read-only model-zoo inventory. Only dataset/architecture/aug1|aug2 subtrees count."""
from project_paths import legacy_path, input_root, runtime_root
from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import re

ROOT = Path(legacy_path('saved_models'))
OUT = Path(legacy_path('model_collection_audit'))
AUGS = ('aug1', 'aug2')
MODEL_EXT = {'.pth', '.pt', '.ckpt', '.safetensors'}
CHECKPOINT_RE = re.compile(r'(?:^|[_-])(?:epoch|snapshot|checkpoint|ckpt)[_-]?(\d+)', re.I)

def checkpoint_kind(name):
    s = Path(name).stem.lower()
    if s in {'final', 'final_model', 'best', 'best_model'} or re.search(r'(?:^|[_-])final(?:$|[_-])', s):
        return 'final'
    m = CHECKPOINT_RE.search(s)
    if m:
        return 'epoch_' + m.group(1)
    if s in {'initial', 'init', 'initial_model'}:
        return 'initial'
    return 'other:' + s

def main():
    if not ROOT.is_dir():
        raise SystemExit('ERROR: model root not found: ' + str(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = []
    ignored = []
    for ds in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        for arch in sorted(p for p in ds.iterdir() if p.is_dir()):
            ignored_names = sorted(p.name for p in arch.iterdir() if p.name not in AUGS)
            if ignored_names:
                ignored.append({'dataset': ds.name, 'architecture': arch.name, 'ignored_entries': ignored_names})
            for aug in AUGS:
                adir = arch / aug
                if not adir.is_dir():
                    summary.append({'dataset':ds.name,'architecture':arch.name,'augmentation':aug,'exists':False,'model_dirs':0,'checkpoint_files':0,'final_files':0,'corruption_dirs':0})
                    continue
                files = sorted(p for p in adir.rglob('*') if p.is_file() and p.suffix.lower() in MODEL_EXT)
                groups = set()
                corruption_groups = set()
                for p in files:
                    rel = p.relative_to(adir)
                    parts = rel.parts
                    # Model folder is first component; a direct file has no model folder.
                    group = parts[0] if len(parts) > 1 else '(directly_in_aug)'
                    groups.add(group)
                    if any(re.search(r'corrupt|noise|label', q, re.I) for q in parts[:-1]):
                        corruption_groups.add(group)
                    rows.append({
                        'dataset':ds.name,'architecture':arch.name,'augmentation':aug,
                        'group':group,'relative_path_in_aug':rel.as_posix(),
                        'checkpoint_filename':p.name,'checkpoint_kind':checkpoint_kind(p.name),
                        'size_bytes':p.stat().st_size,
                        'label_corruption_path_hint':bool(any(re.search(r'corrupt|noise|label', q, re.I) for q in parts[:-1]))
                    })
                summary.append({'dataset':ds.name,'architecture':arch.name,'augmentation':aug,
                                'exists':True,'model_dirs':len(groups),'checkpoint_files':len(files),
                                'final_files':sum(checkpoint_kind(p.name)=='final' for p in files),
                                'corruption_dirs':len(corruption_groups)})
    csv_path = OUT / 'model_checkpoint_inventory.csv'
    with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['dataset','architecture','augmentation','group','relative_path_in_aug','checkpoint_filename','checkpoint_kind','size_bytes','label_corruption_path_hint'])
        writer.writeheader(); writer.writerows(rows)
    report = []
    report.append('MODEL COLLECTION AUDIT — READ ONLY')
    report.append('Root: ' + str(ROOT))
    report.append('Scope: ONLY dataset/architecture/aug1 and aug2 (recursively)')
    report.append('File types: ' + ', '.join(sorted(MODEL_EXT)))
    report.append('WARNING: corruption detection is based on folder/path names only, not actual training labels.')
    report.append('WARNING: directory inventory does not prove how checkpoints were trained.')
    report.append('')
    report.append('SUMMARY BY DATASET / ARCHITECTURE / AUGMENTATION')
    for s in summary:
        report.append(f"{s['dataset']:<16} {s['architecture']:<22} {s['augmentation']:<5} exists={str(s['exists']):<5} groups={s['model_dirs']:<4} ckpts={s['checkpoint_files']:<4} finals={s['final_files']:<4} corruption_groups={s['corruption_dirs']}")
    report.append('')
    report.append('GROUP DETAIL (one line per first-level folder under aug1/aug2)')
    bygroup = defaultdict(list)
    for r in rows:
        bygroup[(r['dataset'],r['architecture'],r['augmentation'],r['group'])].append(r)
    for key, entries in sorted(bygroup.items()):
        kinds = Counter(e['checkpoint_kind'] for e in entries)
        kind_str = ', '.join(f'{k}:{v}' for k,v in sorted(kinds.items()))
        report.append(' / '.join(key) + f' | files={len(entries)} | {kind_str}')
        for e in entries:
            report.append('    ' + e['relative_path_in_aug'])
    report.append('')
    report.append('IGNORED ARCHITECTURE-LEVEL ENTRIES (not counted)')
    for item in ignored:
        report.append(item['dataset'] + '/' + item['architecture'] + ': ' + ', '.join(item['ignored_entries']))
    report.append('')
    report.append('TOTAL: ' + str(len(rows)) + ' checkpoint files within aug1/aug2')
    txt_path = OUT / 'model_collection_report.txt'
    txt_path.write_text('\n'.join(report)+'\n',encoding='utf-8')
    (OUT / 'model_collection_summary.json').write_text(json.dumps({'summary':summary,'ignored':ignored},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Done. Read-only scan completed.')
    print('Checkpoint files:',len(rows))
    print('Report:',txt_path)
    print('CSV:',csv_path)
    print('JSON:',OUT/'model_collection_summary.json')

if __name__ == '__main__':
    main()
