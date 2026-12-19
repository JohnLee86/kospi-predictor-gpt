from conflict_impact import compare
from gap_math import combined
import pytest

def test_compounding():
    assert combined(.1,-.1)==pytest.approx(-.01)
    assert combined(.05,-.01)>0

def test_conflicts_and_future():
    now='2026-12-19T00:00:00Z'
    e=dict(id='a',codes=['1'],title='소송 급락 거래정지',first_seen_at=now,published_at=now,source='x',url='u',scope='company')
    future=dict(e,id='b',first_seen_at='2026-12-20T00:00:00Z')
    r=compare([e,future],{'a'},['1','2'],now)
    assert r[0]['risk_changed'] and r[0]['after']==0 and not r[1]['text_changed']
    assert e['codes']==['1']
