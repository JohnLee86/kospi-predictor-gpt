import pandas as pd
from gapbound import calibrate,prior
def test_conservative_and_delayed():
    x=pd.DataFrame(dict(candidate_gap=.01,candidate=[.02]*150,candidate_estimate=0.,defensive=False))
    y=x.copy()
    y.loc[148:,['candidate_gap','candidate']]=-.01
    assert calibrate(x).equals(calibrate(y))
    assert (calibrate(x)<=prior(x)).all()
    assert calibrate(x).iloc[-1]>0
