#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RQ3 NLP: clean function vs PRF for predicting corruption behavior. CPU only.
Inputs are read-only; outputs are new files in <workspace>/rq4.
"""
from project_paths import legacy_path, input_root, runtime_root
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METRICS = ['accuracy_difference','correctness_disagreement','hard_prediction_disagreement','confusion_js_divergence','js_divergence']
META = ['pair_id','dataset','architecture_A','architecture_B','model_A','model_B','augmentation_A','augmentation_B','checkpoint_A','checkpoint_B','same_architecture']
EPS=1e-12

def js_rows(x,z):
    x=np.maximum(np.asarray(x,dtype=np.float64),EPS);z=np.maximum(np.asarray(z,dtype=np.float64),EPS)
    x=x/x.sum(axis=1,keepdims=True);z=z/z.sum(axis=1,keepdims=True)
    m=(x+z)*.5
    return .5*np.sum(x*(np.log(x)-np.log(m)),axis=1)+.5*np.sum(z*(np.log(z)-np.log(m)),axis=1)

def read_pred(path):
    if not path.is_file():raise FileNotFoundError(path)
    with np.load(path,allow_pickle=False) as z:
        needed={'probs','predictions','labels','accuracy'}
        if needed-set(z.files):raise ValueError(f'{path}: missing {needed-set(z.files)}')
        p=np.asarray(z['probs'],np.float64); pred=np.asarray(z['predictions']).reshape(-1);y=np.asarray(z['labels']).reshape(-1)
        acc=float(np.asarray(z['accuracy']).item())
        ids=np.asarray(z['sample_indices']).reshape(-1) if 'sample_indices' in z.files else None
    if p.ndim!=2 or p.shape[1] not in (3,4) or p.shape[0]!=len(pred) or len(pred)!=len(y):raise ValueError(f'{path}: invalid shapes')
    if not np.isfinite(p).all() or (p< -1e-7).any() or not np.allclose(p.sum(1),1,atol=2e-3):raise ValueError(f'{path}: invalid probabilities')
    if not np.isclose(acc,np.mean(pred==y),atol=2e-4):raise ValueError(f'{path}: inaccurate cached accuracy')
    if ids is not None and (len(ids)!=len(y) or len(np.unique(ids))!=len(ids)):raise ValueError(f'{path}: invalid sample_indices')
    return dict(p=p,pred=pred,y=y,acc=acc,ids=ids)

def check(a,b,pa,pb):
    if a['p'].shape!=b['p'].shape or not np.array_equal(a['y'],b['y']):raise ValueError(f'Cache mismatch: {pa} vs {pb}')
    if (a['ids'] is None)!=(b['ids'] is None):raise ValueError(f'Only one cache has sample_indices: {pa} vs {pb}')
    if a['ids'] is not None and not np.array_equal(a['ids'],b['ids']):raise ValueError(f'sample_indices mismatch: {pa} vs {pb}')

def metrics(a,b):
    y=a['y'];k=a['p'].shape[1];ca=np.zeros((k,k));cb=np.zeros((k,k))
    np.add.at(ca,(y,a['pred']),1);np.add.at(cb,(y,b['pred']),1)
    valid=ca.sum(axis=1)>0
    return dict(accuracy_difference=abs(a['acc']-b['acc']),
        correctness_disagreement=float(np.mean((a['pred']==y)!=(b['pred']==y))),
        hard_prediction_disagreement=float(np.mean(a['pred']!=b['pred'])),
        confusion_js_divergence=float(np.mean(js_rows(ca[valid],cb[valid]))),
        js_divergence=float(np.mean(js_rows(a['p'],b['p']))))

def read_prf(path,expected_shape):
    if not path.is_file():raise FileNotFoundError(path)
    with np.load(path,allow_pickle=False) as z:
        if 'prf' not in z.files:raise ValueError(f'{path}: no prf key')
        p=np.asarray(z['prf'],np.float64)
    if p.shape!=expected_shape:raise ValueError(f'{path}: PRF shape {p.shape} != {expected_shape}')
    if not np.isfinite(p).all():raise ValueError(f'{path}: nonfinite PRF')
    return p

def prf_similarity(a,b):
    norms=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    valid=norms>EPS
    if not valid.all():raise ValueError(f'Zero-norm PRF rows: {int((~valid).sum())}; check original CFLC implementation')
    return float(np.mean(np.sum(a*b,axis=1)/norms))

def corr(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);v=np.isfinite(x)&np.isfinite(y);x=x[v];y=y[v]
    if len(x)<3 or len(np.unique(x))<2 or len(np.unique(y))<2:return np.nan,np.nan,len(x)
    r=spearmanr(x,y)
    return float(r.statistic),float(r.pvalue),len(x)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(legacy_path('')))
    ap.add_argument('--pairs',type=Path)
    ap.add_argument('--shifted',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--skip-prf',action='store_true',help='Only calculate clean functional baselines')
    args=ap.parse_args();root=args.root
    pairs_path=args.pairs or root/'rq3/function_extended_pairs.csv'
    shifted_path=args.shifted or root/'rq4/corruption_function_results_nlp.xlsx'
    out=args.out or root/'rq4/clean_function_baseline_nlp.xlsx'
    pairs=pd.read_csv(pairs_path,dtype={'pair_id':str});pairs=pairs[pairs['dataset'].isin(['agnews','mnli'])].copy()
    if len(pairs)!=132 or pairs.groupby('dataset').size().to_dict()!={'agnews':66,'mnli':66}:raise ValueError('Expected 66 pairs each for AG News and MNLI')
    if pairs['pair_id'].duplicated().any():raise ValueError('Duplicate pair_id')
    if set(META)-set(pairs.columns):raise ValueError(f'Missing metadata: {set(META)-set(pairs.columns)}')
    shifted=pd.read_excel(shifted_path,sheet_name='pair_results',dtype={'pair_id':str})
    required={'pair_id','dataset','corruption','severity',*METRICS}
    if required-set(shifted.columns):raise ValueError(f'Missing shifted columns: {required-set(shifted.columns)}')
    if shifted.duplicated(['pair_id','dataset','corruption','severity']).any():raise ValueError('Duplicate shifted pair-condition')
    clean_rows=[]
    for dataset,g in pairs.groupby('dataset',sort=False):
        pred_mem={};prf_mem={};reference=None
        for _,r in g.iterrows():
            loaded=[]
            for side in ('A','B'):
                ck=str(r[f'checkpoint_{side}']);arch=str(r[f'architecture_{side}']);aug=str(r[f'augmentation_{side}']);model=str(r[f'model_{side}'])
                expected_ck='final_model' if dataset=='mnli' else 'final'
                if ck!=expected_ck:raise ValueError(f'{r.pair_id}: unexpected checkpoint {ck}')
                pred_path=root/'saved_predictions'/dataset/arch/aug/model/f'{ck}_predictions.npz'
                if not pred_path.is_file() and f'prediction_path_{side}' in r.index:
                    pred_path=Path(str(r[f'prediction_path_{side}']))
                if pred_path not in pred_mem:pred_mem[pred_path]=read_pred(pred_path)
                loaded.append((pred_mem[pred_path],pred_path))
            (a,pa),(b,pb)=loaded;check(a,b,pa,pb)
            if reference is None:reference=(a,pa)
            else:check(reference[0],a,reference[1],pa)
            rec={c:r[c] for c in META};rec.update(metrics(a,b))
            rec['clean_prediction_path_A']=str(pa);rec['clean_prediction_path_B']=str(pb)
            if not args.skip_prf:
                prfs=[]
                for side,pred in [('A',a),('B',b)]:
                    ck=str(r[f'checkpoint_{side}']);arch=str(r[f'architecture_{side}']);aug=str(r[f'augmentation_{side}']);model=str(r[f'model_{side}'])
                    pp=root/'saved_prfs'/dataset/arch/aug/model/f'{ck}_prf.npz'
                    if not pp.is_file() and f'prf_path_{side}' in r.index:pp=Path(str(r[f'prf_path_{side}']))
                    if pp not in prf_mem:prf_mem[pp]=read_prf(pp,pred['p'].shape)
                    prfs.append(prf_mem[pp])
                rec['CFLC']=prf_similarity(*prfs)
            clean_rows.append(rec)
        print(f'[OK] {dataset}: {len(g)} pairs, {len(pred_mem)} clean prediction caches, {len(prf_mem)} PRF caches',flush=True)
    clean=pd.DataFrame(clean_rows)
    if set(shifted['pair_id'])!=set(clean['pair_id']):raise ValueError('Shifted pair_id set differs from clean pair_id set')
    merged=shifted.merge(clean[['pair_id']+METRICS+(['CFLC'] if not args.skip_prf else [])],on='pair_id',how='inner',validate='many_to_one',suffixes=('_shift','_clean'))
    if len(merged)!=len(shifted):raise ValueError('Merge lost rows')
    if not np.array_equal(merged['dataset'].astype(str),merged['pair_id'].map(clean.set_index('pair_id')['dataset']).astype(str)):raise ValueError('Dataset mismatch after merge')
    expected_conditions=20
    counts=merged.groupby(['dataset','corruption','severity']).size()
    if len(counts)!=2*expected_conditions or not (counts==66).all():raise ValueError(f'Unexpected shifted condition coverage: {counts.to_dict()}')
    records=[]
    for (dataset,corruption,severity),g in merged.groupby(['dataset','corruption','severity'],sort=True):
        for scope,sub in [('overall',g),('within_architecture',g[g['same_architecture'].astype(bool)]),('cross_architecture',g[~g['same_architecture'].astype(bool)])]:
            for target in METRICS:
                y=sub[target+'_shift']
                for predictor in METRICS+([] if args.skip_prf else ['CFLC']):
                    x=sub[predictor+'_clean'] if predictor in METRICS else sub['CFLC']
                    rho,p,n=corr(x,y)
                    records.append(dict(dataset=dataset,corruption=corruption,severity=int(severity),scope=scope,
                        predictor=('CleanFunction_'+predictor if predictor in METRICS else 'CFLC'),target_metric=target,
                        rho=rho,abs_rho=abs(rho) if np.isfinite(rho) else np.nan,p_value=p,n_pairs=n,
                        expected_sign=('positive' if predictor in METRICS else 'negative')))
    correlations=pd.DataFrame(records)
    # Same-metric baseline comparison is the primary comparison; cross-metric combinations are exploratory.
    correlations['same_metric']=correlations.apply(lambda r:r['predictor']=='CleanFunction_'+r['target_metric'],axis=1)
    primary=correlations[(correlations['predictor']=='CFLC')|correlations['same_metric']].copy()
    summary=primary.groupby(['dataset','scope','predictor','target_metric'],dropna=False).agg(
        mean_abs_rho=('abs_rho','mean'),median_abs_rho=('abs_rho','median'),n_conditions=('abs_rho','count')).reset_index()
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(f'Output exists, refusing to overwrite: {out}; choose --out NEW_PATH')
    with pd.ExcelWriter(out,engine='openpyxl') as w:
        clean.to_excel(w,sheet_name='clean_pair_metrics',index=False)
        correlations.to_excel(w,sheet_name='all_correlations',index=False)
        primary.to_excel(w,sheet_name='primary_comparison',index=False)
        summary.to_excel(w,sheet_name='primary_summary',index=False)
        merged.to_excel(w,sheet_name='merged_pair_conditions',index=False)
    print(f'DONE: {out}\nClean pairs={len(clean)} shifted rows={len(shifted)} correlation rows={len(correlations)}',flush=True)
    print('NOTE: Clean function distances expect positive rho; CFLC similarity expects negative rho. Check signed rho, not only abs_rho.')

if __name__=='__main__':main()
