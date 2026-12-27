import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from night_worker import (BATCH, TEMP, advantages, penalty, restore, save_state,
                          surrogate, token_stats)


class NightTests(unittest.TestCase):
    def test_kl(self):
        head = torch.nn.Linear(4,7,bias=False).requires_grad_(False)
        x, r = [torch.randn(2,5,4,requires_grad=True) for _ in range(2)]
        labels = torch.tensor([[-100,-100,3,1,0],[-100,2,4,1,-100]])
        lp, lengths, _, diagnostic = token_stats(x,r,labels,head)
        kl = penalty(x,r,labels,head)/6
        self.assertAlmostEqual(kl.item(),diagnostic/6,places=5)
        categorical = torch.distributions.Categorical
        p,q = [categorical(logits=head(z[:,:-1])/TEMP) for z in (x,r)]
        expected = torch.distributions.kl_divergence(p,q)[labels[:,1:]!=-100].mean()
        grad = lambda y: torch.autograd.grad(y,x,retain_graph=True)[0]
        torch.testing.assert_close(grad(kl), grad(expected))
        pg = surrogate(lp,lengths,torch.tensor([1.,-1.]))
        torch.testing.assert_close(grad(pg),grad(pg+0*kl))
        zero = advantages(torch.zeros(1,4)).flatten()[:2]
        uniform = surrogate(lp,lengths,zero)
        self.assertEqual(grad(uniform).norm(),0)
        self.assertGreater(grad(uniform+.01*kl).norm(),0)
        kl.backward()
        self.assertIsNone(r.grad)

    def test_recovery(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        p = torch.nn.Parameter(torch.ones(2,device=device))
        opt = torch.optim.AdamW([p])
        def advance(history):
            offset = BATCH*len(history)
            opt.zero_grad()
            (p * (torch.rand_like(p)+torch.rand(1).item()+random.random()+np.random.rand())).sum().backward()
            opt.step()
            return history+[list(range(offset,offset+BATCH))]
        with TemporaryDirectory() as d:
            path = Path(d)/"state-001.pt"
            one = advance([])
            save_state(path,{},one,[p],opt)
            advance(one)
            expected = p.detach().clone()
            (Path(d)/"state-002.tmp").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                restore(path,{"changed":True},[p],opt)
            opt = torch.optim.AdamW([p])
            history = advance(restore(path,{},[p],opt))
            self.assertEqual(sum(history,[]),list(range(2*BATCH)))
            torch.testing.assert_close(p,expected,rtol=0,atol=0)

    def test_production_update_matches_e3(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from copy import deepcopy
        from train_grpo import update as e3
        from night_worker import update

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.default = torch.nn.Embedding(10,5)
                self.reference = torch.nn.Embedding(10,5).requires_grad_(False)
                self.lm_head = torch.nn.Linear(5,10).requires_grad_(False)

            def get_base_model(self):
                return self

            def set_adapter(self,name,**kwargs):
                self.name = name

            def model(self,input_ids,**kwargs):
                return SimpleNamespace(last_hidden_state=getattr(self,self.name)(input_ids))

        original=Toy()
        examples=[([1,2,3,4],2),([1,2,6],2)]*4
        adv=torch.tensor([1.,-1.]*4)
        def step(fn,a,*args):
            m=deepcopy(original)
            params=list(m.default.parameters())
            optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.)
            with patch.object(torch.Tensor,"cuda",lambda t:t):
                stats=fn(m,optimizer,params,examples,a,0,*args)
            torch.testing.assert_close(m.reference.weight,original.reference.weight)
            self.assertIsNone(m.reference.weight.grad)
            return m.default.weight,stats
        old,s=step(e3,adv)
        new,t=step(update,adv,0.,8)
        torch.testing.assert_close(new,old,atol=0,rtol=0)
        self.assertEqual(s["grad_norm"],t["grad_norm"])
        zeros=torch.zeros_like(adv)
        self.assertFalse(step(update,zeros,0.,4)[1]["applied"])
        a,u=step(update,zeros,.04,4)
        b,v=step(update,zeros,.04,8)
        self.assertTrue(u["applied"])
        torch.testing.assert_close(a.grad,b.grad)

