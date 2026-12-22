import pandas as pd
import numpy as np
from twotail_target import signed_tail

def test_two_tails():
    y=pd.Series([.1,0,-.03,-.08,.5,None])
    np.testing.assert_allclose(signed_tail(y),[.07,0,0,-.05,.27,np.nan])
    assert signed_tail(y).equals(-signed_tail(-y))
