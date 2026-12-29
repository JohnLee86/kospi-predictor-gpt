from alpha63 import adjust
import pandas as pd
def test_delay_and_regime():
    d=pd.DataFrame(dict(candidate=[1.,0,0,0,0],pool=0.,pool_estimate=0.,candidate_estimate=0.,defensive=[0,1,0,1,0]))
    assert adjust(d).tolist()==[0,0,0,0,.03/64]

def test_common_shock():
    d=pd.DataFrame(dict(candidate=[.01]*10,pool=.01,pool_estimate=.001,candidate_estimate=.001,defensive=False))
    assert adjust(d).equals(d.candidate_estimate)
