"""Candidate reconstruction of manuscript's signed, two-level equal-dataset Spearman protocol.
Consumes pair-level results; never uses legacy Fisher/large-pool summary sheets.
Requires complete matched pairs; undefined correlations exclude the entire unit
for the corresponding target and scope, so all methods use the same units.
Average eligible unit correlations within each dataset, then average datasets equally.
Verify against the final paper tables before claiming exact reproduction.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METRICS=['accuracy_difference','correctness_disagreement','hard_prediction_disagreement','confusion_js_divergence','js_divergence']
BASELINES={'cka':'CKA','pwcca':'PWCCA','rsa':'RSA','procrustes':'Procrustes_similarity','knn_jaccard':'kNN_Jaccard','gulp':'GULP_similarity'}
KEY=['dataset','pair_id']
IDENTITY=['architecture','architecture_A','architecture_B','model_A','model_B','augmentation_A','augmentation_B','checkpoint_A','checkpoint_B']
METHODS=['CFLC',*BASELINES.values()]

def read(path,sheet):
    return pd.read_excel(path,sheet_name=sheet,dtype={'pair_id':str})

def join(left,right,columns,exact=True):
    # Check the identities present in both files before dropping metadata.
    ids=[c for c in IDENTITY if c in left and c in right]
    if right[KEY].isna().any().any() or right.duplicated(KEY).any(): raise ValueError('Missing or duplicate score key')
    if left[KEY].isna().any().any():raise ValueError('Missing target key')
    if exact and set(map(tuple,left[KEY].to_numpy()))!=set(map(tuple,right[KEY].to_numpy())):raise ValueError('Pair coverage mismatch')
    m=left.merge(right[KEY+ids+columns],on=KEY,how='left',validate='many_to_one',suffixes=('','__reference'),indicator=True)
    if not (m['_merge']=='both').all():raise ValueError('Unmatched pairs')
    for c in ids:
        if not m[c].astype(str).eq(m[c+'__reference'].astype(str)).all():raise ValueError(f'Pair identity mismatch: {c}')
    return m.drop(columns=['_merge',*[c+'__reference' for c in ids]])

def clean_scores(root,mod,rq):
    suffix='_nlp' if mod=='nlp' else ''
    if rq==2:
        d=read(root/'rq2'/f'function_prf_results{suffix}.xlsx','pair_results');sheet='function_pairs'
    else:
        d=read(root/'rq3'/f'function_extended_results{suffix}.xlsx','pair_results');sheet='extended_pairs'
        if mod=='vision':d=d[d.dataset.isin(['cifar10','cifar100','tinyimagenet'])].copy()
    if d.duplicated(KEY).any():raise ValueError('Duplicate clean pair')
    for name,column in BASELINES.items():
        b=read(root/'rq4'/f'{name}_results{suffix}.xlsx',sheet)
        if rq!=2 and mod=='vision':b=b[b.dataset.isin(['cifar10','cifar100','tinyimagenet'])]
        d=join(d,b,[column])
    return d

def as_bool(s):
    vals=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    if vals.isna().any():raise ValueError('Invalid same_architecture flag')
    return vals

def compute(d,unit,scopes,compare_clean=False):
    if d[unit+['pair_id']].isna().any().any() or d.duplicated(unit+['pair_id']).any():raise ValueError('Duplicate/missing unit-pair key')
    rows=[]
    for key,g in d.groupby(unit,sort=True,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        meta=dict(zip(unit,key))
        for scope in scopes:
            sub=g if scope=='overall' else g[as_bool(g.same_architecture)==(scope=='within_architecture')]
            for metric in METRICS:
                preds=['CFLC',metric+'_clean'] if compare_clean else METHODS
                arr=sub[[*preds,metric]].apply(pd.to_numeric,errors='coerce').to_numpy(float)
                if not np.isfinite(arr).all():raise ValueError(f'Nonfinite pair values: {meta}, {scope}, {metric}')
                valid=len(arr)>=3 and all(np.unique(arr[:,i]).size>=2 for i in range(arr.shape[1]))
                for i,pred in enumerate(preds):
                    rho=float(spearmanr(arr[:,i],arr[:,-1]).statistic) if valid else np.nan
                    rows.append({**meta,'scope':scope,'function_metric':metric,'method':'CleanFunction' if pred.endswith('_clean') else pred,'rho':rho,'n_pairs':len(arr),'eligible':valid})
    return pd.DataFrame(rows)

def summarize(rows,by):
    d=rows[rows.eligible].copy()
    if d.empty:raise ValueError('No eligible units')
    if 'dataset' not in d or d.dataset.isna().any():
        raise ValueError('Dataset identity required for two-level averaging')
    if 'modality' in d and (d.groupby('dataset').modality.nunique()>1).any():
        raise ValueError('Dataset name occurs in multiple modalities; disambiguate dataset IDs')
    dataset_keys=list(dict.fromkeys([*by,'dataset','method']))
    per_dataset=d.groupby(dataset_keys,dropna=False).agg(
        dataset_signed_rho=('rho','mean'),n_units=('rho','size')).reset_index()
    # No weighting by the number of conditions or model pairs in a dataset.
    a=per_dataset.groupby([*by,'method'],dropna=False).agg(
        mean_signed_rho=('dataset_signed_rho','mean'),
        n_units=('n_units','sum'),n_datasets=('dataset_signed_rho','size')).reset_index()
    a['abs_mean_rho']=a.mean_signed_rho.abs()
    # Rank similarity methods only; clean-function predictor is separate.
    a['rank']=np.nan
    keep=a.method!='CleanFunction'
    a.loc[keep,'rank']=a[keep].groupby(by,dropna=False).abs_mean_rho.rank(method='min',ascending=False)
    return a

def one_modality(root,mod,rq):
    clean=clean_scores(root,mod,rq)
    if rq==2:
        a=compute(clean,['dataset','architecture'],['overall'])
        return a.assign(family='clean',modality=mod)
    suffix='_nlp' if mod=='nlp' else ''
    targets=[('corruption', ['dataset','corruption','severity'])] if rq==3 else [('adversarial',['dataset','attack']+(['source_architecture','epsilon_numerator'] if mod=='vision' else []))]
    if rq==3 and mod=='nlp':targets.append(('ood',['dataset','ood_dataset','round']))
    # Dedicated clean function reconstruction, not legacy pooled correlation.
    cf=read(root/'rq4'/('clean_function_baseline_nlp.xlsx' if mod=='nlp' else 'clean_function_vision/vision_clean_pair_metrics.xlsx'),'clean_pair_metrics')
    cf=cf.rename(columns={m:m+'_clean' for m in METRICS})
    clean=join(clean,cf,[m+'_clean' for m in METRICS])
    out=[]
    for family,unit in targets:
        t=read(root/'rq4'/f'{family}_function_results{suffix}.xlsx','pair_results')
        # Each observed condition must cover all clean pairs for its dataset.
        for _,g in t.groupby(unit,dropna=False):
            expected=clean[clean.dataset.isin(g.dataset)]
            if set(map(tuple,g[KEY].to_numpy()))!=set(map(tuple,expected[KEY].to_numpy())):raise ValueError(f'Incomplete {family} condition pair coverage')
        t=join(t,clean,METHODS+[m+'_clean' for m in METRICS],exact=(family!='ood'))
        # Compare representation/CFLC methods separately from clean function so
        # a constant clean distance cannot invalidate otherwise eligible methods.
        a=compute(t,unit,['overall','within_architecture','cross_architecture'])
        b=compute(t,unit,['overall','within_architecture','cross_architecture'],True)
        out.extend([a.assign(family=family,modality=mod,comparison='similarity'),b[b.method.isin(['CFLC','CleanFunction'])].assign(family=family,modality=mod,comparison='clean_function')])
    return pd.concat(out,ignore_index=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--rq',type=int,choices=[2,3,4],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--modality',choices=['vision','nlp','both'],default='both');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    mods=['vision','nlp'] if a.modality=='both' else [a.modality]
    rows=pd.concat([one_modality(a.workspace/m,m,a.rq) for m in mods],ignore_index=True)
    if 'comparison' not in rows:rows['comparison']='similarity'
    rows['family']=rows.family.astype(str)
    summary=summarize(rows,['comparison','scope','function_metric'])
    by_family=summarize(rows,['comparison','family','scope','function_metric'])
    by_dataset=summarize(rows,['comparison','dataset','scope','function_metric'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with pd.ExcelWriter(a.output,engine='openpyxl') as w:
        rows.to_excel(w,sheet_name='unit_correlations',index=False)
        summary.to_excel(w,sheet_name='equal_dataset_summary',index=False)
        by_family.to_excel(w,sheet_name='by_family',index=False)
        by_dataset.to_excel(w,sheet_name='by_dataset',index=False)
    print(a.output)
if __name__=='__main__':main()
