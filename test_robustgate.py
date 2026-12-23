import pandas as pd
from robustgate import robust

def test_single_shock():
    x=pd.DataFrame({'x':[1]*100})
    y=pd.DataFrame({'a':[0]*99+[.3],'b':[0]*100})
    assert 0<robust(x,y).predict(x)[0,0]<.0002
