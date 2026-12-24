import pandas as pd
import numpy as np
from attribution import components

def test_constant_premium():
    x=pd.DataFrame({c:range(50) for c in 'breadth shock momentum risk beta spread forecast'.split()})
    market=x.beta*.001
    y=pd.DataFrame(dict(net=market+.002,residual=market-.001))
    m,a=components(x,y,market,x)
    np.testing.assert_allclose(a[:,0],.002)
    np.testing.assert_allclose(a[:,1],-.001)
