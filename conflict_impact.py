"""Shadow feature sensitivity only, never mutate the production join."""
from collections import defaultdict
from multimodal import text_features

def compare(events,excluded,codes,cutoff):
    by_code=defaultdict(list)
    market=[]
    for e in events:
        if e['scope']=='market':market.append(e)
        else:
            for c in e['codes']:by_code[c].append(e)
    out=[]
    for c in codes:
        pool=by_code[c]+market
        a=text_features(pool,c,cutoff)
        b=text_features([e for e in pool if e['id'] not in excluded],c,cutoff)
        out.append(dict(code=c,text_changed=a['news_text']!=b['news_text'],before=a['news_count'],after=b['news_count'],negative_before=a['news_negative_flags'],negative_after=b['news_negative_flags'],risk_changed=(a['news_negative_flags']>=3)!=(b['news_negative_flags']>=3)))
    return out
