from neighbors import local
import pandas as pd
import numpy as np

def test_lag_clip_risk():
    d=pd.DataFrame(dict(pool=[1.,1.,0.,0.],pool_estimate=0.,defensive=[True,False,False,True],adjusted=0.))
    assert np.allclose(local(d),[0,0,0,.03/33])

def test_neighbors_limit():
    d=pd.DataFrame(dict(pool=[.01]*50,pool_estimate=0.,adjusted=0.,defensive=False))
    assert np.isclose(local(d)[-1],.005)
