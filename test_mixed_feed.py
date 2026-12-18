import pytest
import collect_context as c
def test_mixed(monkeypatch):
    xml='<rss><channel><title>DART : (유가)카카오의 공시</title>'+''.join(f'<item><title>(유가){n} - 보고서</title><link>x</link><pubDate>{d}</pubDate></item>' for n,d in [('카카오','2026-12-18T00:00:00Z'),('카카오페이','2026-12-18T00:00:00Z'),('카카오','2026-12-18T00:00:00')])+'</channel></rss>'
    monkeypatch.setattr(c,'get',lambda url:xml)
    q=[]
    args=('url','DART companyRSS','ko','company_release','company',['035720'],None)
    events=c.feed(*args,'카카오',q)
    assert len(events)==1 and len(q)==2 and all(not x['codes'] for x in q)
    with pytest.raises(ValueError):c.feed(*args,'카카오페이',q)
    market=c.feed('url','DART','ko','company_release','company',aliases={'035720':['카카오']})
    assert len(market)==1 and all('카카오페이' not in e['title'] for e in market)
