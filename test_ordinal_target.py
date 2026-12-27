import pandas as pd
from ordinal_target import percentile

def test_day_ties():
    x=pd.DataFrame(dict(date=[1,1,1,2],y=[2,2,3,-99]))
    assert percentile(x).tolist()==[.5,.5,1,1]
