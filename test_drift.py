import pandas as pd
from drift import adjustment

def test_embargo_and_start():
    x=pd.Series([1.]*90)
    a=adjustment(x)
    assert a.iloc[:61].eq(0).all() and a.iloc[61]==1
    x.iloc[66:]=20
    assert adjustment(x).iloc[:68].equals(a.iloc[:68])
    assert adjustment(x).iloc[68]>1
