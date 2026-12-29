from regret import weight
import pandas as pd
def test_delay_regime():
    d=pd.DataFrame(dict(candidate=[1.,0,0,0],prior=0.,adjusted=[1.,0,0,0],defensive=[True,False,True,True]))
    w=weight(d)
    assert (w[:3]==.5).all() and .73<w[3]<.74

def test_equal():
    d=pd.DataFrame(dict(candidate=range(100),prior=.01,adjusted=.01,defensive=False))
    assert (weight(d)==.5).all()
