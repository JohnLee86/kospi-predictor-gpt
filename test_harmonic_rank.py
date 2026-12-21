import pandas as pd
from harmonic_rank import consensus

def test_balanced_and_isolated():
    x=pd.DataFrame(dict(date=[1,1,1,2],net=[1,2,3,99],direction=[3,2,1,99]))
    y=consensus(x)
    assert y.idxmax()==3 and y[1]>y[0]==y[2]
    assert y[:3].equals(consensus(x[:3]))
