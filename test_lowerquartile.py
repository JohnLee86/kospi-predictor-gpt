import pandas as pd
import numpy as np
from lowerquartile import lower

def test_fixed_returns():
    x=pd.DataFrame({c:range(50) for c in 'breadth shock momentum risk beta spread forecast'.split()})
    y=pd.DataFrame(dict(market=0,net=.01,residual=-.02),index=x.index)
    np.testing.assert_allclose(lower(x,y,x.iloc[:2],[True,False],.001),[-.019,.011])
