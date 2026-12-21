import pandas as pd
from beta_rank import stratify

def test_balanced():
    x=pd.DataFrame(dict(date=1,beta=range(300),residual=range(300)))
    assert x[stratify(x)>=-20].groupby(x.beta//60).size().tolist()==[20]*5
    assert x[stratify(x)>=-20].beta.min()==40

def test_future():
    x=pd.DataFrame(dict(date=1,beta=range(300),residual=range(300)))
    y=pd.concat([x,x.assign(date=2,residual=999)],ignore_index=True)
    assert stratify(x).equals(stratify(y).iloc[:300])
