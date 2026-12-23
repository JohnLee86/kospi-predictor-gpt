import pandas as pd
from risk_switch import features

def test_embargo():
    d=pd.DataFrame(dict(market=range(50),breadth=.5,net_beta=1,residual_beta=.9,expected=0))
    x=features(d)
    d.loc[38:,'market']=500
    assert features(d).iloc[:40].equals(x.iloc[:40])
    assert features(d).iloc[40].risk!=x.iloc[40].risk
