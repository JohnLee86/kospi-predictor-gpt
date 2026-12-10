import unittest
import numpy as np
import pandas as pd
from target70 import calibrate, select_rows, measure, block_precision, FEATURES, DAY_FEATURES

class SelectiveForecastTests(unittest.TestCase):
    def test_outcome_columns_are_never_model_features(self):
        forbidden={'target','target_date','target_mean','day_target','next_return','next_open','next_volume'}
        self.assertFalse(forbidden.intersection(FEATURES))
        self.assertFalse(forbidden.intersection(DAY_FEATURES))

    def test_future_outcomes_cannot_calibrate_current_probabilities(self):
        rng=np.random.default_rng(123)
        dates=pd.date_range('2022-01-01',periods=120)
        past=pd.DataFrame({'date':np.repeat(dates,50),'raw':rng.uniform(.2,.8,6000),'target':rng.integers(0,2,6000)})
        past['target_date']=past.date+pd.Timedelta(days=1)
        cutoff=pd.Timestamp('2022-05-01')
        future=past.iloc[:100].copy();future['date']=cutoff;future['target_date']=cutoff+pd.Timedelta(days=1)
        a=pd.concat([past,future],ignore_index=True)
        first,n,last=calibrate(a,[.4,.6],cutoff)
        a.loc[a.target_date>=cutoff,'target']=1-a.loc[a.target_date>=cutoff,'target']
        second,n2,last2=calibrate(a,[.4,.6],cutoff)
        np.testing.assert_array_equal(first,second)
        self.assertEqual(n,n2)
        self.assertLess(pd.Timestamp(last),cutoff)

    def example(self):
        return pd.DataFrame({'date':pd.to_datetime(['2024-01-02','2024-01-03','2024-01-04']),'code':['000001','000002','000003'],'calibrated':[.8,.6,.4],'market_probability':[.8,.8,.8],'target':[1.,0.,1.],'next_open':[100.,100.,100.],'next_volume':[1000,1000,1000],'close':[100.,100.,100.],'next_return':[.01,-.01,.01]})

    def test_abstention_keeps_full_date_denominator(self):
        p=self.example();policy={'score':'calibrated','top':1,'minimum_probability':.7,'market_minimum':0}
        r,d,_=measure(p,policy)
        self.assertEqual(r['picks'],1);self.assertEqual(r['active_days'],1)
        self.assertEqual(r['total_days'],3);self.assertEqual(r['coverage'],1/3)
        self.assertEqual(len(d),3);self.assertEqual(int((d.n==0).sum()),2)

    def test_changing_outcomes_does_not_change_selection(self):
        p=self.example();policy={'score':'calibrated','top':1,'minimum_probability':.5,'market_minimum':0}
        first=select_rows(p,policy).code.tolist();p['target']=1-p.target
        self.assertEqual(first,select_rows(p,policy).code.tolist())

    def test_zero_trades_is_not_seventy_percent_accuracy(self):
        p=self.example();policy={'score':'calibrated','top':1,'minimum_probability':.99,'market_minimum':0}
        r,d,_=measure(p,policy)
        self.assertIsNone(r['precision']);self.assertEqual(r['picks'],0)
        self.assertEqual(block_precision(d),[None,None])

if __name__=='__main__':unittest.main()
