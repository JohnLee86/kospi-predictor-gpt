from bilingual_screen import screen
def test_market_without_ticker():
    a=dict(id='a',language='ko',title='나스닥 2% 하락',published_at='2026-12-18T01:30:00+09:00')
    b=dict(id='b',language='en',title='Nasdaq off 2.0%',published_at='2026-12-17T16:50:00Z')
    assert len(screen([a,b]))==1
    assert not screen([a,dict(b,title='KOSPI off 2%')])
    assert not screen([a,dict(b,published_at='2026-12-17T16:50:00')])
