import pandas as pd
from downup_target import centered_up

def test_peer_zero_and_date_isolation():
    x=pd.DataFrame(dict(date=1,down=range(10),up=[1,1,1,0,0,0,1,0,1,0]))
    assert centered_up(x).tolist()==[0,0,.5,-.5,0,0,.5,-.5,.5,-.5]
    y=pd.concat([x,x.assign(date=2,up=0)],ignore_index=True)
    assert centered_up(y)[:10].equals(centered_up(x))
