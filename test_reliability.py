import pandas as pd
from reliability import calibrate
def test_lag_and_isolation():
    x=pd.DataFrame(dict(candidate=-.02,candidate_estimate=.001,defensive=False),index=range(50))
    y=x.copy()
    y.loc[48:,'candidate']=.03
    assert calibrate(x).equals(calibrate(y))
    assert calibrate(x).iloc[-1]<0
    x.loc[49,'defensive']=True
    assert calibrate(x).iloc[-1]==.001
