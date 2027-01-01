from gapblocks import stable
import pandas as pd
def test_unanimity_and_delay():
    x=pd.Series(.01,index=range(128))
    assert stable(x,x).iloc[-2]==0
    assert stable(x,x).iloc[-1]>0
    y=x.copy()
    y.iloc[:42]*=-1
    assert stable(x,y).iloc[-1]==0
    y=x.copy()
    y.iloc[-2:]=-1
    assert stable(x,x).equals(stable(x,y))
