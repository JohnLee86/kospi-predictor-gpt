import pandas as pd
from hurdle_rank import triple

def test_hurdle():
    x=pd.DataFrame(dict(date=[1,1,1,2],net=[1,2,3,9],direction=[1,2,3,9],hurdle=[1,3,2,9]))
    assert triple(x)[:3].equals(triple(x.iloc[:3]))
    assert triple(x)[2]>triple(x)[1]>triple(x)[0]
    x.loc[2,'hurdle']=None
    assert pd.isna(triple(x)[2])
