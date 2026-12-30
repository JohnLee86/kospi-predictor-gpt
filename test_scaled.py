from scaled_target import scaled
import pandas as pd
import numpy as np
def test_scale():
    x=pd.DataFrame(dict(y=[-.01,.01,.01,.01,None],gap=0.,vol=[.01,.01,.02,0,.01]))
    assert np.allclose(scaled(x),np.tanh([-1,1,.5,2,np.nan]),equal_nan=True)
