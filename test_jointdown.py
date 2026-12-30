import pandas as pd
from jointdown_target import joint
def test_joint():
    x=pd.DataFrame(dict(up=[1,0,1,1,1],y=[.01,.01,-.01,0,None]))
    assert joint(x)[:4].tolist()==[1,0,0,0]
    assert pd.isna(joint(x)[4])
