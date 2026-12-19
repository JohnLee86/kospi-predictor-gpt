"""Review-only link candidates. Never assign a code from query order."""
from collections import defaultdict
from multimodal import identity,utc
from observation_audit import conflicts
import re

def classify(rows,names):
    issues=conflicts(rows)
    grouped=defaultdict(list)
    for row in rows:
        k=identity(row)
        if k in issues:grouped[k].append(row)
    result={}
    # Avoid matching a shorter issuer inside a longer listed security.
    labels=sorted({n.casefold() for n in names.values() if len(n)>=2},key=lambda n:(-len(n),n))
    pattern=re.compile('|'.join(map(re.escape,labels)))
    for k,b in grouped.items():
        codes=sorted({c for row in b for c in row.get('codes',[])})
        status='ambiguous'
        hits=[]
        try:
            available=max(utc(r[field]) for r in b for field in ('published_at','first_seen_at')).isoformat()
        except (ValueError,KeyError,TypeError):
            available=None
        if not available:status='time_unknown'
        elif set(issues[k])!={'codes'}:status='version_or_scope_conflict'
        elif any(c not in names for c in codes):status='unknown_code'
        else:
            title=b[0]['title'].casefold()
            hits=sorted(set(pattern.findall(title)))
            if len(hits)==1:
                matched=[c for c in codes if names[c].casefold()==hits[0]]
                if len(matched)==1:status='single_lexical_candidate'
        result[k]=dict(status=status,query_codes=codes,mentions=hits,review_after=available)
    return result
