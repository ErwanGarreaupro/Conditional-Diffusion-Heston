import unittest
import numpy as np
import pandas as pd
from src.market import split_prices,garch_paths,garch_fit
class MarketTests(unittest.TestCase):
    def test_splits(self):
        r=np.random.default_rng(1).normal(0,.01,2000); close=pd.Series(100*np.exp(np.r_[0,r.cumsum()])); tr,va,te,rt=split_prices(close,60,20)
        self.assertLessEqual(tr[2][-1]+20,va[2][0]); self.assertLessEqual(va[2][-1]+20,te[2][0]); np.testing.assert_allclose(rt,r[:1400]); np.testing.assert_allclose(te[1][0],r[te[2][0]:te[2][0]+20])
    def test_garch(self):
        rng=np.random.default_rng(2); r=rng.normal(0,.01,1000); fit=garch_fit(r); x=garch_paths(r[:120].reshape(2,60),10,20,rng,fit); self.assertEqual(x.shape,(2,10,20)); self.assertTrue(np.isfinite(x).all())
