import os, unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.final_correlations import compute,summarize,METRICS,METHODS,join
from project_paths import legacy_path

class Stage3Tests(unittest.TestCase):
    def test_paths(self):
        with patch.dict(os.environ,{'PRF_INPUT_ROOT':'/tmp/input','PRF_WORKSPACE':'/tmp/out/vision'}):
            self.assertEqual(legacy_path('saved_models/a'),'/tmp/input/saved_models/a')
            self.assertEqual(legacy_path('rq2/function_pairs.csv'),'/tmp/out/vision/rq2/function_pairs.csv')
        with patch.dict(os.environ,{'PRF_INPUT_ROOT':'/tmp/input','PRF_WORKSPACE':'/tmp/out/nlp'}):
            self.assertEqual(legacy_path('rq2/function_pairs.csv'),'/tmp/out/nlp/rq2/function_pairs.csv')
    def test_equal_unit_signed_mean(self):
        data=[]
        for ds,n,sign in [('a',3,1),('b',7,-1)]:
            for i in range(n):data.append(dict(dataset=ds,pair_id=str(i),**{m:i for m in METRICS},**{m:sign*i for m in METHODS}))
        rows=compute(pd.DataFrame(data),['dataset'],['overall'])
        r=summarize(rows,['scope','function_metric'])
        self.assertTrue(np.allclose(r.mean_signed_rho,0))
        self.assertTrue((r.n_units==2).all())
    def test_unequal_units_equal_datasets(self):
        # Dataset a contributes 3 positive correlations, b contributes 1 negative.
        # Flat unit average would be +0.5; manuscript two-level mean is zero.
        rows=[]
        for ds,units,sign in [('a',3,1),('b',1,-1)]:
            for u in range(units):
                for i in range(4):
                    rows.append(dict(dataset=ds,condition=u,pair_id=str(i),
                                     **{m:i for m in METRICS},**{m:sign*i for m in METHODS}))
        r=compute(pd.DataFrame(rows),['dataset','condition'],['overall'])
        a=summarize(r,['scope','function_metric'])
        self.assertTrue(np.allclose(a.mean_signed_rho,0))
        self.assertTrue((a.n_units==4).all())
        self.assertTrue((a.n_datasets==2).all())
        b=summarize(r,['dataset','scope','function_metric'])
        self.assertTrue(np.allclose(b[b.dataset=='a'].mean_signed_rho,1))
        self.assertTrue(np.allclose(b[b.dataset=='b'].mean_signed_rho,-1))
        self.assertTrue((b.n_datasets==1).all())
    def test_rank_after_signed_dataset_mean(self):
        r=pd.DataFrame([dict(dataset=ds,scope='overall',function_metric='js',method=m,
                             rho=rho,eligible=True)
                        for ds,m,rho in [('a','CFLC',1),('b','CFLC',-1),
                                         ('a','CKA',-.4),('b','CKA',-.6)]])
        a=summarize(r,['scope','function_metric']).set_index('method')
        self.assertAlmostEqual(a.loc['CKA','mean_signed_rho'],-.5)
        self.assertEqual(a.loc['CKA','rank'],1)
        self.assertEqual(a.loc['CFLC','rank'],2)
    def test_identity_mismatch(self):
        a=pd.DataFrame({'dataset':['a'],'pair_id':['1'],'model_A':['m1']});b=a.assign(model_A='m2',CFLC=.5)
        with self.assertRaises(ValueError):join(a,b,['CFLC'])
    def test_scopes_and_common_eligibility(self):
        n=6;d=pd.DataFrame(dict(dataset=['a']*n,pair_id=list(map(str,range(n))),same_architecture=[True]*3+[False]*3,**{m:np.arange(n) for m in METRICS},**{m:np.arange(n) for m in METHODS}))
        d.loc[:2,'CFLC']=0
        r=compute(d,['dataset'],['overall','within_architecture','cross_architecture'])
        self.assertTrue(r[r.scope=='overall'].eligible.all())
        self.assertFalse(r[r.scope=='within_architecture'].eligible.any())
        self.assertTrue(r[r.scope=='cross_architecture'].eligible.all())
