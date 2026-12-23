import pandas as pd
from yearvote import votes

def test_excluded_year():
    x=pd.DataFrame({'a':range(6)},index=pd.date_range('2019',periods=6,freq='180D').astype(str))
    y=pd.DataFrame({'a':range(6),'b':range(6)},index=x.index)
    p=votes(x,y,x,False)
    y.iloc[0]=1000
    q=votes(x,y,x,False)
    assert p.omit_2019.equals(q.omit_2019)
    assert not p.omit_2020.equals(q.omit_2020)
