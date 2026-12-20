from volscale import scale
from tail_interval import interval
import numpy as np,pandas as pd,pytest
def test_vol_scale():
    y=scale(pd.Series([.01,.01,-.01]),pd.Series([0,.01,.01]))
    assert list(y)==[2.,1.,-1.]
def test_paired():
    x=np.arange(60)*.001
    assert np.allclose(interval(x+.02,x),[.02,.02])
    with pytest.raises(ValueError):interval(x,x[:-1])
