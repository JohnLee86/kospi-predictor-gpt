import pandas as pd
from cashdom_target import cashdom
def test_cost_and_missing():
    d=pd.DataFrame(dict(y=[-.01,0,.01,None,.01]))
    w=pd.Series([.8,.6,.7,.9,None])
    result=cashdom(d,w)
    assert result[:3].tolist()==[0.,0.,.7]
    assert result[3:].isna().all()
