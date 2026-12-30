from margin_target import margin
import pandas as pd
import numpy as np
def test_gap_and_cost():
    x=pd.DataFrame(dict(y=[-.01,.01,.1,-.1,.02],gap=[.02,-.02,.1,0,None]))
    assert np.allclose(margin(x),[-.01,-.00726,.03,-.03,np.nan],equal_nan=True)
