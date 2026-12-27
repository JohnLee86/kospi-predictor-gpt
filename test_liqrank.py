import pandas as pd
from liqrank_target import within

def test_groups_and_ties():
    x=pd.DataFrame(dict(date=1,liq=range(10),y=[1,1,3,2,4,5,7,6,9,8]))
    assert within(x).tolist()==[.75,.75,1,.5,.5,1,1,.5,1,.5]
    y=pd.concat([x,x.assign(date=2,y=0)],ignore_index=True)
    assert within(y)[:10].equals(within(x))
