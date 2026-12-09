import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from predictor import demo
from research import prepare, CLOSE_FEATURES, build_model, block_ci

class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        path=Path(cls.temp.name)/'demo.csv'; demo(path)
        cls.prices=pd.read_csv(path,dtype={'code':str},parse_dates=['date'])

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_close_features_ignore_future_prices(self):
        p=self.prices.copy(); day=sorted(p.date.unique())[-30]
        first=prepare(p,save=False)
        p.loc[p.date>day,'close']*=3
        second=prepare(p,save=False)
        a=first[first.date<=day].sort_values(['code','date'])[CLOSE_FEATURES]
        b=second[second.date<=day].sort_values(['code','date'])[CLOSE_FEATURES]
        pd.testing.assert_frame_equal(a,b)

    def test_gap_is_not_a_next_day_label(self):
        p=self.prices.copy(); day=sorted(p.date.unique())[-20]
        code=p.code.iloc[0]
        prior=sorted(p.date.unique())[-21]
        p=p[~((p.code==code)&(p.date==day))]
        f=prepare(p,save=False)
        row=f[(f.code==code)&(f.date==prior)].iloc[0]
        self.assertTrue(np.isnan(row.target))

    def test_boosting_has_no_random_early_stopping_split(self):
        self.assertFalse(build_model('close_boost').early_stopping)

    def test_paired_block_confidence_is_zero_for_identical_results(self):
        ci=block_ci(np.zeros(100))
        self.assertEqual(ci,{'mean':0.,'low95':0.,'high95':0.})

if __name__=='__main__': unittest.main()
