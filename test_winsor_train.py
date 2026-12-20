from winsor_train import clip_training
from scope_review import measure
import pandas as pd
def test_only_training_clipped():
    x=pd.DataFrame({'y':range(101)})
    trimmed,lo,hi=clip_training(x)
    assert (lo,hi)==(1,99)
    assert trimmed.y.min()==1 and trimmed.y.max()==99
    assert x.y.iloc[0]==0 and x.y.iloc[-1]==100

def test_scope_impact():
    now='2026-12-20T11:00:00Z'
    e=dict(id='a',codes=['1'],title='소송 급락 거래정지',first_seen_at=now,published_at=now,source='s',url='x',scope='company')
    summary,_=measure([e,dict(e,id='b',scope='market',title='market')],{'a','b'},['1','2'],now)
    assert summary['company']['changed']==1
    assert summary['market']['changed']==2
    assert summary['company']['risk_changed']==1 and summary['market']['risk_changed']==0
