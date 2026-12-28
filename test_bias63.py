from bias63 import adjust
import pandas as pd
def test_delay_and_regime():
    d=pd.DataFrame(dict(candidate=[1.,0,0,0,0],candidate_estimate=0.,defensive=[0,1,0,1,0]))
    assert adjust(d).tolist()==[0,0,0,0,.03/64]
