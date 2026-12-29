import unittest
import numpy as np
import torch
from src.architecture import ContextPredictor
from src.evaluation import scale,drawdown,joint_mmd,paired_ci
class V2Tests(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(ContextPredictor(60,20)(torch.zeros(3,20),torch.ones(3,1),torch.zeros(3,60)).shape,(3,20))
    def test_scale(self):
        x=np.arange(24.).reshape(2,4,3); np.testing.assert_allclose(scale(x,1.3).mean(1),x.mean(1))
    def test_drawdown(self):
        self.assertAlmostEqual(drawdown(np.array([np.log(.8)])),.2)
    def test_identical(self):
        y=np.arange(12.).reshape(4,3); x=np.repeat(y[:,None,:],4,1); self.assertAlmostEqual(joint_mmd(x,y,y),0); self.assertEqual(paired_ci(x,x,y,B=20),[0,0,0])
