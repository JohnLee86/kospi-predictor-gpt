from gaplag import calibrate
import pandas as pd

def test_lag():
    x=pd.DataFrame(dict(candidate_gap=.01,candidate=.02,candidate_estimate=0.,defensive=False),index=range(80))
    y=x.copy()
    y.loc[50:,['candidate_gap','candidate']]=-.03
    assert calibrate(x)[:52].equals(calibrate(y)[:52])
    assert calibrate(x).iloc[-1]>0
    x.loc[79,'defensive']=True
    assert calibrate(x).iloc[-1]==0
