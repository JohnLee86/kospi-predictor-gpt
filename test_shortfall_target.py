import pandas as pd
from shortfall_target import shortfall

def test_threshold():
    y=shortfall(pd.Series([.1,0,-.03,-.08,-.5,None]))
    assert y[:5].tolist()==[0,0,0,-.05,-.27]
    assert pd.isna(y.iloc[-1])
