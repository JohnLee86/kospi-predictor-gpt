import pandas as pd
import numpy as np
from severity import severity

def test_tail_only():
    x=pd.DataFrame({'x':[1,2,3,4]})
    m,t=severity(x,pd.Series([.2,-.01,-.02,-.02]))
    assert t==.01
    np.testing.assert_allclose(m.predict(x),.02)
