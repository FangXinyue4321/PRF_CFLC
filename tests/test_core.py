"""CPU-only tests for the shared core; no dataset or checkpoint required."""
import contextlib
import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from core import inference, prf, similarity, convergence, weight_perturbation as wp


class Recurrent(nn.Module):
    def forward(self, input_ids, lengths):
        return torch.stack((input_ids.float().sum(1), lengths.float()),dim=1)


class Transformer(nn.Module):
    def forward(self, input_ids, attention_mask):
        s=(input_ids*attention_mask).float().sum(1)
        return SimpleNamespace(logits=torch.stack((s,-s),dim=1))


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(15)
        np.random.seed(15)
        self.model=nn.Linear(4,3,bias=False)
        self.x=torch.randn(6,4)
        self.loader=[(self.x[:3],torch.zeros(3)),(self.x[3:],torch.zeros(3))]

    def test_ablation_and_restore(self):
        model=nn.Linear(4,3,bias=False)
        with torch.no_grad(): model.weight.fill_(1)
        backup=wp.apply_weight_ablation(model,'weight',0.25)
        self.assertEqual(int((model.weight==0).sum()),3)
        wp.restore_weight(model,'weight',backup)
        self.assertTrue(torch.equal(model.weight,backup))

    def test_vision_inference(self):
        # The original Vision path: ordinary Tensor output, softmax per batch.
        expected=torch.cat([torch.softmax(self.model(x),dim=1).detach() for x,_ in self.loader]).numpy()
        np.testing.assert_array_equal(inference.inference(self.model,self.loader,'cpu'),expected)

    def test_recurrent_inference(self):
        ids=torch.tensor([[1,2],[2,3]]); lengths=torch.tensor([2,1]); m=Recurrent()
        expected=torch.softmax(m(ids,lengths),dim=1).numpy()
        np.testing.assert_array_equal(inference.inference(m,[(ids,lengths,torch.zeros(2))],'cpu'),expected)

    def test_transformer_inference(self):
        ids=torch.tensor([[1,2],[2,3]]); mask=torch.tensor([[1,1],[1,0]]); m=Transformer()
        expected=torch.softmax(m(ids,mask).logits,dim=1).numpy()
        np.testing.assert_array_equal(inference.inference(m,[dict(input_ids=ids,attention_mask=mask,labels=torch.zeros(2))],'cpu'),expected)

    def test_prf_mean_then_normalize(self):
        base=np.zeros((3,2),dtype=np.float32)
        a=np.array([[2,0],[0,0],[1e-14,0]],dtype=np.float32)
        b=np.array([[0,1],[0,0],[1e-14,0]],dtype=np.float32)
        expected=np.array([[2/np.sqrt(5),1/np.sqrt(5)],[0,0],[1e-14,0]],dtype=np.float32)
        np.testing.assert_allclose(prf.compute_prf_direction(base,[a,b]),expected,rtol=1e-6,atol=0)

    def test_prf_same_as_legacy_success_path(self):
        # Reference uses the original order: accumulate predictions, restore after each trial.
        backup=self.model.weight.detach().clone()
        np.random.seed(7)
        base=inference.inference(self.model,self.loader,'cpu'); arr=[]
        for _ in range(5):
            b=wp.apply_weight_ablation(self.model,'weight',.25)
            arr.append(inference.inference(self.model,self.loader,'cpu'))
            wp.restore_weight(self.model,'weight',b)
        expected=prf.compute_prf_direction(base,arr)
        np.random.seed(7)
        with contextlib.redirect_stdout(io.StringIO()):
            actual=prf.estimate_prf(self.model,self.loader,'weight',5,.25,'cpu')
        np.testing.assert_array_equal(actual,expected)
        self.assertTrue(torch.equal(self.model.weight,backup))

    def test_prf_restores_after_exception(self):
        original=self.model.weight.detach().clone()
        base=inference.inference(self.model,self.loader,'cpu')
        with patch.object(prf,'inference',side_effect=[base,RuntimeError('injected')]):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError,'injected'):
                prf.estimate_prf(self.model,self.loader,'weight',2,.25,'cpu')
        self.assertTrue(torch.equal(self.model.weight,original))

    def test_cflc_ilc_ils(self):
        a=np.array([[1.,0.],[0.,1.]])
        np.testing.assert_allclose(similarity.compute_cflc(a,-a)['values'],[-1,-1])
        self.assertAlmostEqual(similarity.compute_ilc(np.stack([a,a]))['mean'],1)
        self.assertAlmostEqual(similarity.compute_ils(a[None],20)['mean'],0)

    def test_convergence(self):
        x=np.array([[[1.,0.],[1.,0.]],[[0.,1.],[0.,1.]]])
        for r in convergence.compute_convergence_curve(x,[1,2]).values(): self.assertAlmostEqual(r['mean'],1)


if __name__=='__main__': unittest.main()
