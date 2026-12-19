from association_shadow import classify
from liquidity_cost import assumed_cost
import numpy as np,pandas as pd

def test_nested_names():
    e=dict(title='카카오페이 공시',source='s',url='u',published_at='2026-12-01T01:00:00Z',first_seen_at='2026-12-01T01:01:00Z',codes=['1'])
    f=dict(e,codes=['2'],first_seen_at='2026-12-01T01:02:00Z')
    names={'1':'카카오','2':'카카오페이'}
    a=classify([e,f],names)
    assert a==classify([f,e],names)
    r=next(iter(a.values()))
    assert r['mentions']==['카카오페이'] and '01:02' in r['review_after']
    assert next(iter(classify([e,dict(f,title='수정')],names).values()))['status']=='version_or_scope_conflict'

def test_cost_ties_and_date_isolation():
    x=pd.DataFrame(dict(date=[1,1,1,2,2],liq=[30,20,10,40,40]))
    assert np.allclose(assumed_cost(x),[.002,.003,.004,.003,.003])
