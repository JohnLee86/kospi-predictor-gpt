import pandas as pd
import numpy as np
from tailbalance import pick_models

def test_upside_only():
    x=pd.DataFrame({'risk':[1,2,3,4]})
    d=pd.DataFrame({'net':[-.2,.01,.02,-.1,.5],'residual':[.1,.1,.1,.02,.5]})
    m,p,a,c=pick_models(x,d,-1)
    assert p==.5 and c==.01
    np.testing.assert_allclose(a.predict(x),.02)
