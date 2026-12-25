import pandas as pd
import numpy as np
from poolrisk import pool_models

def test_pool_only_and_train_only():
    x=pd.DataFrame({'x':[1,2,3,4]})
    d=pd.DataFrame({'pool':[.2,-.01,-.02,-.02,-.5],'market':[.1]*5})
    m,p,a,c=pool_models(x,d)
    assert p==.5 and c==.01
    np.testing.assert_allclose(a.predict(x),.02)
