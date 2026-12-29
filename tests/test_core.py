import unittest
import numpy as np
import torch
from src.data import simulate,Params
from src.diffusion import schedule
from src.metrics import scores,conditional_path_mmd
class Tests(unittest.TestCase):
    def test_bs(self):
        p=Params(); r,_=simulate('bs',30000,3,np.random.default_rng(1)); self.assertAlmostEqual(r.mean(),(p.mu-p.sigma**2/2)*p.dt,delta=.00015); self.assertAlmostEqual(r.std(),p.sigma*np.sqrt(p.dt),delta=.0002); self.assertLess(abs(np.corrcoef(r.T)[0,1]),.02)
    def test_schedule(self):
        _,a,b=schedule(torch.linspace(0,1,100)); torch.testing.assert_close(a*a+b*b,torch.ones_like(a))
    def test_metrics(self):
        x=np.zeros((2,4,3)); self.assertEqual(scores(x,x[:,0])['energy'],0); self.assertAlmostEqual(conditional_path_mmd(x,x),0); self.assertGreater(conditional_path_mmd(x,x+2),0)
    def test_heston(self):
        r,v=simulate('heston',100,500,np.random.default_rng(2)); self.assertTrue(np.isfinite(r).all()); self.assertTrue(np.isfinite(v).all())
if __name__=='__main__': unittest.main()
