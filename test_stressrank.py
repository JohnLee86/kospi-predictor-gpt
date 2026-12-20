from risk_trace import trace
from stressrank import rank_score
import pandas as pd
def test_threshold():
    assert list(rank_score(pd.Series([.01,.01]),pd.Series([.01,.01]),pd.Series([.34,.35])))==[1,.01]
def test_trace_only_conflicts():
    now='2026-12-20T12:00:00Z'
    e=dict(id='a',title='다른회사 소송 급락 거래정지',source='x',url='u',codes=['a'],scope='company',first_seen_at=now,published_at=now)
    assert trace([e],{'a'},{'a':'우리회사'},now)['a']['changed']
    assert not trace([e],{'a'},{'a':'다른회사'},now)
    assert not trace([e],set(),{'a':'우리회사'},now)
