import pandas as pd
from lossprob import fit_risk

def test_strict_boundary():
    x=pd.DataFrame({'x':[0,1,2,3]})
    m,t=fit_risk(x,pd.Series([0,-.01,-.011,-.02]))
    assert t==.5
    assert m.predict_proba(x)[0,1]<m.predict_proba(x)[3,1]
