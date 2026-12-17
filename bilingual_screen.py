"""Research flags only. Market headlines often have no stock code."""
from collections import defaultdict
from datetime import datetime,timezone
import re
entities={'fed':r'연준|연방준비제도|\bfed\b|federal reserve','nasdaq':'나스닥|nasdaq','nvidia':'엔비디아|nvidia','samsung':'삼성전자|samsung electronics','hynix':'하이닉스|hynix','kospi':'코스피|kospi','sp500':r's\s*&\s*p\s*500'}
patterns={k:re.compile(v,re.I) for k,v in entities.items()}
def screen(events):
    groups=defaultdict(lambda:defaultdict(set))
    for e in events:
        if e.get('language') not in ('ko','en'):continue
        try:t=datetime.fromisoformat(e.get('published_at') or '')
        except ValueError:continue
        if t.tzinfo is None:continue
        title=e['title']
        numbers=re.findall(r'(?<![\d.])(\d+(?:\.\d+)?)\s*%',title)
        if not numbers:continue
        for key,pat in patterns.items():
            if not pat.search(title):continue
            for n in numbers:
                groups[(key,t.astimezone(timezone.utc).date().isoformat(),float(n))][e['language']].add(e['id'])
    return [dict(entity=k[0],utc_date=k[1],pct=k[2],ko=sorted(v['ko']),en=sorted(v['en'])) for k,v in groups.items() if len(v)==2]
