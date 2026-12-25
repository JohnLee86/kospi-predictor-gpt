import pandas as pd
import numpy as np
from pickrisk import pick_models

def test_labels_follow_risk_and_training_dates():
    x=pd.DataFrame({'risk':[1,2,3,4]})
    d=pd.DataFrame({'net':[.2,-.01,-.02,.1,-.5],'residual':[.1,.1,.1,-.02,-.5]})
    m,p,a,c=pick_models(x,d)
    assert p==.5 and c==.01
    np.testing.assert_allclose(a.predict(x),.02)
