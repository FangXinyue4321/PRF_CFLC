#!/usr/bin/env python3
"""RQ4 adversarial Step 1: pairwise functional distances on adversarial caches."""
from project_paths import legacy_path, input_root, runtime_root
from pathlib import Path
import numpy as np
import pandas as pd

PAIR_PATH=Path(legacy_path('rq3/function_extended_pairs.csv'))
CACHE_ROOT=Path(legacy_path('saved_predictions/rq4_adversarial'))
OUT_ROOT=Path(legacy_path('rq4')); OUT_PATH=OUT_ROOT/'adversarial_function_results.xlsx'
DATASETS=['cifar10','cifar100','tinyimagenet']; ATTACKS=['fgsm','pgd']; EPS_NUMS=[1,2,4,6,8]
SOURCES={'cifar10':['densenet40','resnet18','vgg11'],'cifar100':['densenet121','resnet34','vgg16'],'tinyimagenet':['vit_tiny','resnet50']}
EXPECTED={'cifar10':153,'cifar100':153,'tinyimagenet':66}; EPS=1e-12
META=['pair_id','dataset','architecture_A','architecture_B','model_A','model_B','augmentation_A','augmentation_B','checkpoint_A','checkpoint_B','same_architecture','same_augmentation','architecture_relation','augmentation_relation','pair_type']
METRICS=['accuracy_difference','correctness_disagreement','hard_prediction_disagreement','confusion_js_divergence','js_divergence']

def load_cache(p):
    if not p.exists(): raise FileNotFoundError(p)
    with np.load(p,allow_pickle=False) as z:
        req={'probs','predictions','labels','accuracy','sample_indices'}; miss=req-set(z.files)
        if miss: raise KeyError(f'{p}: missing {sorted(miss)}')
        return dict(probs=np.asarray(z['probs'],dtype=np.float64),pred=np.asarray(z['predictions']).reshape(-1),labels=np.asarray(z['labels']).reshape(-1),indices=np.asarray(z['sample_indices']).reshape(-1),acc=float(np.asarray(z['accuracy']).reshape(-1)[0]))

def path_for(r,side,attack,eps_num,source):
    return CACHE_ROOT/str(r['dataset'])/attack/f'eps_{eps_num}_255'/f'source_{source}'/str(r[f'architecture_{side}'])/str(r[f'augmentation_{side}'])/str(r[f'model_{side}'])/f"{r[f'checkpoint_{side}']}_predictions.npz"

def validate(a,b,pa,pb):
    if a['probs'].shape!=b['probs'].shape: raise ValueError(f'prob shape mismatch: {pa} vs {pb}')
    if not np.array_equal(a['labels'],b['labels']): raise ValueError(f'label mismatch: {pa} vs {pb}')
    if not np.array_equal(a['indices'],b['indices']): raise ValueError(f'sample_indices mismatch: {pa} vs {pb}')

def norm(x):
    x=np.clip(np.asarray(x,dtype=np.float64),EPS,None); return x/x.sum(1,keepdims=True)
def row_js(p,q):
    p,q=norm(p),norm(q); m=.5*(p+q); return .5*np.sum(p*(np.log(p)-np.log(m)),1)+.5*np.sum(q*(np.log(q)-np.log(m)),1)
def conf(labels,pred,k):
    m=np.zeros((k,k),dtype=np.float64); np.add.at(m,(labels.astype(int),pred.astype(int)),1); return m
def conf_js(y,a,b,k):
    A,B=conf(y,a,k),conf(y,b,k); valid=A.sum(1)>0; return float(np.mean(row_js(A[valid],B[valid])))
def compute(a,b):
    y=a['labels']; return {
      'accuracy_A':a['acc'],'accuracy_B':b['acc'],'accuracy_difference':abs(a['acc']-b['acc']),
      'correctness_disagreement':float(np.mean((a['pred']==y)!=(b['pred']==y))),
      'hard_prediction_disagreement':float(np.mean(a['pred']!=b['pred'])),
      'confusion_js_divergence':conf_js(y,a['pred'],b['pred'],a['probs'].shape[1]),
      'js_divergence':float(np.mean(row_js(a['probs'],b['probs']))) }

def save(rows):
    OUT_ROOT.mkdir(parents=True,exist_ok=True); df=pd.DataFrame(rows)
    with pd.ExcelWriter(OUT_PATH,engine='openpyxl') as w:
        df.to_excel(w,sheet_name='pair_results',index=False)
        if len(df): df.groupby(['dataset','attack','source_architecture','epsilon_numerator'],dropna=False).agg(n_pairs=('pair_id','size'),**{f'mean_{m}':(m,'mean') for m in METRICS}).reset_index().to_excel(w,sheet_name='condition_summary',index=False)
def existing():
    if not OUT_PATH.exists(): return [],set()
    d=pd.read_excel(OUT_PATH,sheet_name='pair_results'); rows=d.to_dict('records'); done=set(zip(d.pair_id.astype(str),d.attack.astype(str),d.source_architecture.astype(str),d.epsilon_numerator.astype(int))); print(f'Resume: {len(rows)} rows'); return rows,done

def main():
    pairs=pd.read_csv(PAIR_PATH); pairs=pairs[pairs.dataset.isin(DATASETS)].copy()
    for ds,n in EXPECTED.items():
        if (pairs.dataset==ds).sum()!=n: raise ValueError(f'{ds} pair count mismatch')
    rows,done=existing(); print('='*80); print('RQ4 ADVERSARIAL FUNCTION ANALYSIS'); print('GPU/model inference: NOT USED')
    for ds in DATASETS:
      dp=pairs[pairs.dataset==ds].reset_index(drop=True)
      for attack in ATTACKS:
       for source in SOURCES[ds]:
        for e in EPS_NUMS:
          print(f'\n{ds} | {attack} | source={source} | eps={e}/255'); mem={}; added=0
          for _,r in dp.iterrows():
            key=(str(r.pair_id),attack,source,e)
            if key in done: continue
            pa,pb=path_for(r,'A',attack,e,source),path_for(r,'B',attack,e,source)
            for p in (pa,pb):
                if str(p) not in mem: mem[str(p)]=load_cache(p)
            a,b=mem[str(pa)],mem[str(pb)]; validate(a,b,pa,pb)
            out={c:r[c] for c in META}; out.update({'attack':attack,'source_architecture':source,'epsilon_numerator':e,'epsilon':e/255.0,'epsilon_text':f'{e}/255'}); out.update(compute(a,b)); out.update({'prediction_path_A':str(pa),'prediction_path_B':str(pb)})
            rows.append(out); done.add(key); added+=1
          save(rows); print(f'Added {added}; total={len(rows)}')
    expected=sum(EXPECTED[d]*len(SOURCES[d])*len(ATTACKS)*len(EPS_NUMS) for d in DATASETS)
    if len(rows)!=expected: raise ValueError(f'Expected {expected}, got {len(rows)}')
    print(f'\nDONE: {OUT_PATH}\nRows: {len(rows)}')
if __name__=='__main__': main()
