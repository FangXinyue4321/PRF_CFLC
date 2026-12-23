#!/usr/bin/env python3
"""RQ4 NLP non-clean pairwise function distances; CPU-only, strict cache checks."""
from project_paths import legacy_path, input_root, runtime_root
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PAIR_PATH=Path(legacy_path('rq3/function_extended_pairs.csv'))
PRED_ROOT=Path(legacy_path('saved_predictions'))
OUT_ROOT=Path(legacy_path('rq4'))
METRICS=['accuracy_difference','correctness_disagreement','hard_prediction_disagreement','confusion_js_divergence','js_divergence']
META=['pair_id','dataset','architecture_A','architecture_B','model_A','model_B','augmentation_A','augmentation_B','checkpoint_A','checkpoint_B','same_architecture','same_augmentation','architecture_relation','augmentation_relation','pair_type']
EPS=1e-12


def read_cache(path, expected_n=None):
    if not path.is_file(): raise FileNotFoundError(f'Missing prediction cache: {path}')
    with np.load(path,allow_pickle=False) as z:
        needed={'probs','predictions','labels','accuracy'}
        if needed-set(z.files): raise KeyError(f'{path}: missing {needed-set(z.files)}')
        p=np.asarray(z['probs'],np.float64)
        y=np.asarray(z['labels']).reshape(-1).astype(np.int64)
        pred=np.asarray(z['predictions']).reshape(-1).astype(np.int64)
        acc=float(np.asarray(z['accuracy']).reshape(-1)[0])
        ids=np.asarray(z['sample_indices']).reshape(-1).astype(np.int64) if 'sample_indices' in z.files else None
    if p.ndim!=2 or p.shape[1] not in (3,4): raise ValueError(f'{path}: invalid probs shape {p.shape}')
    n,k=p.shape
    if expected_n is not None and n!=expected_n: raise ValueError(f'{path}: expected {expected_n} samples, got {n}')
    if len(y)!=n or len(pred)!=n or (ids is not None and len(ids)!=n): raise ValueError(f'{path}: array length mismatch')
    if not np.isfinite(p).all() or (p < -1e-7).any(): raise ValueError(f'{path}: invalid probability values')
    if not np.allclose(p.sum(1),1,atol=2e-3): raise ValueError(f'{path}: probabilities do not sum to 1')
    if np.any((y<0)|(y>=k)) or np.any((pred<0)|(pred>=k)): raise ValueError(f'{path}: labels/predictions outside class range')
    if ids is not None and len(np.unique(ids))!=n: raise ValueError(f'{path}: duplicate sample_indices')
    if not np.isclose(acc,np.mean(pred==y),atol=2e-4): raise ValueError(f'{path}: cached accuracy inconsistent with predictions')
    return dict(p=p,y=y,pred=pred,ids=ids,acc=acc)


def check_pair(a,b,pa,pb):
    if a['p'].shape!=b['p'].shape: raise ValueError(f'probability shapes differ: {pa} vs {pb}')
    if not np.array_equal(a['y'],b['y']): raise ValueError(f'labels/order differ: {pa} vs {pb}')
    if (a['ids'] is None)!=(b['ids'] is None): raise ValueError(f'sample_indices availability differs: {pa} vs {pb}')
    if a['ids'] is not None and not np.array_equal(a['ids'],b['ids']): raise ValueError(f'sample_indices differ: {pa} vs {pb}')


def js_rows(x,z):
    x=np.maximum(x,EPS); z=np.maximum(z,EPS)
    x=x/x.sum(axis=1,keepdims=True); z=z/z.sum(axis=1,keepdims=True)
    m=(x+z)/2
    return .5*np.sum(x*(np.log(x)-np.log(m)),axis=1)+.5*np.sum(z*(np.log(z)-np.log(m)),axis=1)


def function_distances(a,b):
    y=a['y']; k=a['p'].shape[1]
    ca=np.zeros((k,k),float); cb=np.zeros((k,k),float)
    np.add.at(ca,(y,a['pred']),1); np.add.at(cb,(y,b['pred']),1)
    valid=ca.sum(1)>0
    return dict(accuracy_A=a['acc'],accuracy_B=b['acc'],
      accuracy_difference=abs(a['acc']-b['acc']),
      correctness_disagreement=float(np.mean((a['pred']==y)!=(b['pred']==y))),
      hard_prediction_disagreement=float(np.mean(a['pred']!=b['pred'])),
      confusion_js_divergence=float(np.mean(js_rows(ca[valid],cb[valid]))),
      js_divergence=float(np.mean(js_rows(a['p'],b['p']))))


def pairs_for(mode):
    if not PAIR_PATH.exists(): raise FileNotFoundError(PAIR_PATH)
    d=pd.read_csv(PAIR_PATH,dtype={'pair_id':str})
    required=set(META)
    if required-set(d.columns): raise KeyError(f'pair CSV missing {required-set(d.columns)}')
    d=d[d.dataset.isin(['mnli'] if mode=='ood' else ['agnews','mnli'])].copy()
    expected={'mnli':66} if mode=='ood' else {'agnews':66,'mnli':66}
    for ds,n in expected.items():
        if int((d.dataset==ds).sum())!=n: raise ValueError(f'{ds}: expected {n} extended pairs, got {int((d.dataset==ds).sum())}')
    if d.pair_id.isna().any() or d.pair_id.duplicated().any(): raise ValueError('duplicate/missing pair_id')
    for side in ('A','B'):
        for _,r in d.iterrows():
            ck=str(r[f'checkpoint_{side}']); arch=str(r[f'architecture_{side}'])
            expected_ck='final_model' if r.dataset=='mnli' else 'final'
            if ck!=expected_ck: raise ValueError(f'{r.pair_id}: unexpected checkpoint {ck}')
            if arch not in ({'bert_base_uncased','albert_base_v2'} if r.dataset=='mnli' else {'lstm','gru'}): raise ValueError(f'{r.pair_id}: unexpected architecture {arch}')
    return d


def cache_path(row,side,mode,condition):
    ds=str(row.dataset); arch=str(row[f'architecture_{side}']); aug=str(row[f'augmentation_{side}']); model=str(row[f'model_{side}'])
    ck=str(row[f'checkpoint_{side}']); filename=f'{ck}_predictions.npz'
    if mode=='corruption':
        kind,severity=condition
        return PRED_ROOT/'rq4_corruption_nlp'/ds/kind/f'severity_{severity}'/arch/aug/model/filename
    if mode=='adversarial':
        (attack,)=condition
        return PRED_ROOT/'rq4_adversarial_nlp'/ds/attack/arch/aug/model/filename
    (round_name,)=condition
    return PRED_ROOT/'rq4_ood'/'anli'/round_name/arch/aug/model/filename


def run(mode,conditions,outfile,expected_n):
    global PAIR_PATH
    parser=argparse.ArgumentParser(description=f'RQ4 NLP {mode} functional distances')
    parser.add_argument('--pair-path',type=Path,default=PAIR_PATH)
    parser.add_argument('--overwrite',action='store_true',help='recalculate output even if it exists')
    args=parser.parse_args()
    PAIR_PATH=args.pair_path
    pairs=pairs_for(mode)
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    output=OUT_ROOT/outfile
    if output.exists() and not args.overwrite:
        raise FileExistsError(f'{output} exists; pass --overwrite to recompute (read-only inputs)')
    rows=[]
    print(f'RQ4 NLP {mode.upper()} | pairs={len(pairs)} | conditions={len(conditions)} | GPU=not used',flush=True)
    for condition in conditions:
        mem={}; reference={}; added=0
        for _,r in pairs.iterrows():
            ds=str(r.dataset)
            pa=cache_path(r,'A',mode,condition); pb=cache_path(r,'B',mode,condition)
            n=expected_n(ds,condition)
            for path in (pa,pb):
                if str(path) not in mem: mem[str(path)]=read_cache(path,n)
            a,b=mem[str(pa)],mem[str(pb)]
            check_pair(a,b,pa,pb)
            # Every model within the same condition must share identical labels and sample ordering.
            if ds not in reference: reference[ds]=(a,pa)
            else: check_pair(reference[ds][0],a,reference[ds][1],pa)
            rec={col:r[col] for col in META}
            rec.update(function_distances(a,b))
            rec.update(prediction_path_A=str(pa),prediction_path_B=str(pb))
            if mode=='corruption': rec.update(corruption=condition[0],severity=condition[1])
            elif mode=='adversarial': rec.update(attack=condition[0])
            else: rec.update(ood_dataset='anli',round=condition[0])
            rows.append(rec); added+=1
        print(f'  {condition}: {added} pairs, {len(mem)} caches checked',flush=True)
    expected=len(pairs)*len(conditions)
    if len(rows)!=expected: raise ValueError(f'expected {expected} rows, got {len(rows)}')
    df=pd.DataFrame(rows)
    group=['dataset','corruption','severity'] if mode=='corruption' else (['dataset','attack'] if mode=='adversarial' else ['dataset','ood_dataset','round'])
    summary=df.groupby(group,dropna=False).agg(n_pairs=('pair_id','size'),**{f'mean_{x}':(x,'mean') for x in METRICS}).reset_index()
    with pd.ExcelWriter(output,engine='openpyxl') as w:
        df.to_excel(w,sheet_name='pair_results',index=False)
        summary.to_excel(w,sheet_name='condition_summary',index=False)
    print(f'DONE: {output} | {len(df)} rows | all checked',flush=True)

if __name__=='__main__':
    run('corruption',[(c,s) for c in ('typo','word_delete','word_swap','synonym_replace') for s in range(1,6)],'corruption_function_results_nlp.xlsx',lambda ds,c: 7600 if ds=='agnews' else 9815)
