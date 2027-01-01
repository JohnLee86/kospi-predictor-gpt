import pandas as pd
from softcash_target import softcash
def test_boundary_and_missing():
    d=pd.DataFrame(dict(y=[-.003,0,.003,None,.1]))
    w=pd.Series([.8,.8,.8,.9,None])
    r=softcash(d,w)
    assert 0<r[0]<r[1]<r[2]<.8 and r[1]==.4
    assert r[3:].isna().all()
