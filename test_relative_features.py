import pandas as pd
import numpy as np
from relative_features import relative,centered_target

def test_same_date_only():
    x=pd.DataFrame(dict(date=[1,1,2,2],a=[1,3,4,8],y=[.02,-.02,.5,.1]))
    z=relative(x,['a'])
    assert np.allclose(z.a,[-1,1,-2,2])
    assert np.allclose(centered_target(x),[.02,-.02,.1,-.1])
    x.loc[x.date==2,'a']=999
    x.y=0
    assert relative(x,['a']).iloc[:2].equals(z.iloc[:2])
