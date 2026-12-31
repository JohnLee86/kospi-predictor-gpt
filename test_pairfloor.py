from pairfloor_target import floor_rank
import pandas as pd
import numpy as np
def test_rank_by_day():
    x=pd.DataFrame(dict(y=[-.01,.01,.02,.01,.1],gap=[.1,0,0,0,None],date=[1,1,1,2,2]))
    assert np.allclose(floor_rank(x),[1/3,1/3,2/3,1,np.nan],equal_nan=True)
