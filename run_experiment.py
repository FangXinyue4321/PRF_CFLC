"""Run one experiment in an isolated modality-specific child process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import sys

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))

# Keep local project modules ahead of installed packages (notably datasets).
# Script parent is included for legacy sibling imports.
BOOTSTRAP = '''import sys, runpy
from pathlib import Path
root, repo, script, *args = sys.argv[1:]
modality = Path(root).name
experiment_dirs = [str(p / modality) for p in sorted((Path(repo) / 'experiments').iterdir()) if (p / modality).is_dir()]
sys.path[:0] = [root, str(Path(script).parent), repo, *experiment_dirs]
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")
'''

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    ls = sub.add_parser('list'); ls.add_argument('group', nargs='?', choices=list(CATALOG)); ls.add_argument('--modality', choices=['vision','nlp'])
    run = sub.add_parser('run'); run.add_argument('modality', choices=['vision','nlp']); run.add_argument('path'); run.add_argument('--dry-run', action='store_true'); run.add_argument('--output-root', type=Path, help='Base directory; modality is appended'); run.add_argument('--input-root', type=Path, default=Path(os.environ.get('PRF_INPUT_ROOT', ROOT / 'external_data'))); run.add_argument('args', nargs='*')
    # Pass script flags after --, retaining those flags unchanged.
    argv = sys.argv[1:]; tail=[]
    if '--' in argv:
        i=argv.index('--'); tail=argv[i+1:]; argv=argv[:i]
    a=p.parse_args(argv)
    if a.action=='list':
        for group, rows in CATALOG.items():
            if a.group and a.group!=group:continue
            print('\n'+group)
            for r in rows:
                if a.modality and r['modality']!=a.modality:continue
                print(f"  {r['modality']:6s} {r.get('repo_path',r['path'])} [{r['status']}]")
        return 0
    matches=[r for rows in CATALOG.values() for r in rows if r['modality']==a.modality and a.path in (r['path'], r.get('repo_path'))]
    if not matches: p.error('Script is not in the selected experiment manifest.')
    if matches[0]['status']=='dependency':p.error('This module is an imported helper, not an experiment entry point.')
    runtime=ROOT/'runtime'/a.modality; entry=matches[0]; script=ROOT/entry['repo_path'] if 'repo_path' in entry else runtime/entry['path']
    if not script.is_file(): p.error(f'Missing script: {script}')
    env=os.environ.copy(); env.pop('PYTHONPATH',None); env.pop('PRF_PRIVATE_DATASET_ROOT',None)
    base=(a.output_root or ROOT/'results').expanduser().resolve()
    inputs=a.input_root.expanduser().resolve()
    workspace=(base/a.modality).resolve()
    # Keep generated outputs separate from external datasets and checkpoints.
    def overlaps(left, right):
        return left.is_relative_to(right) or right.is_relative_to(left)
    other = (base / ('nlp' if a.modality == 'vision' else 'vision')).resolve()
    if overlaps(workspace, inputs):
        p.error('Choose a modality workspace disjoint from the input-data root.')
    if overlaps(workspace, other):
        p.error('Vision and NLP workspaces must be separate (including symlinks).')
    for protected in ('core', 'runtime', 'experiments', 'evaluation', 'tests', 'docs', 'tools'):
        if overlaps(workspace, ROOT / protected):
            p.error('The output workspace must not overlap repository source directories.')
    for bucket in ('datasets', 'saved_models'):
        if overlaps(workspace, (inputs / bucket).resolve()):
            p.error('The output workspace must not overlap external inputs, including symlinks.')
    env.update(PRF_INPUT_ROOT=str(inputs), PRF_WORKSPACE=str(workspace), PRF_MODALITY=a.modality, PRF_RQ1_OUTPUT_ROOT=str(workspace/'rq1'))
    print(f'Input root: {inputs}\nWorkspace: {workspace}',flush=True)
    command=[sys.executable,'-E','-c',BOOTSTRAP,str(runtime),str(ROOT),str(script),*a.args,*tail]
    print(f'Modality: {a.modality}\nRuntime: {runtime}\nScript: {script}\nStatus: {matches[0]["status"]}',flush=True)
    print('Explicit script path flags can override defaults; use new workspace output paths only.',flush=True)
    if a.dry_run:return 0
    workspace.mkdir(parents=True,exist_ok=True)
    if script.name=='rq4_nlp_agnews_corruption_prediction_cache.py':
        source=inputs/'datasets'/'agnews'
        if any(source.glob('test.jsonl.rq4*backup')):
            p.error('AG News input has a legacy backup; verify the original clean file before proceeding.')
        with tempfile.TemporaryDirectory(prefix='agnews_private_',dir=workspace) as tmp:
            shutil.copytree(source,Path(tmp)/'agnews')
            env['PRF_PRIVATE_DATASET_ROOT']=tmp
            return subprocess.call(command,cwd=runtime,env=env)
    return subprocess.call(command,cwd=runtime,env=env)

if __name__=='__main__':raise SystemExit(main())
