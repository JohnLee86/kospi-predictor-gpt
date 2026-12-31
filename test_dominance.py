from dominance_target import dominance
import pandas as pd
import numpy as np
def test_strict_and_isolated():
    x=pd.DataFrame(dict(y=[-.01,.01,.02,.01,.1],gap=[.1,0,0,0,None],date=[1,1,1,2,2]))
    assert np.allclose(dominance(x),[0,0,.5,np.nan,np.nan],equal_nan=True)
    assert dominance(x.iloc[:3].assign(y=0)).sum()==0
