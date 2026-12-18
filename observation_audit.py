"""Track title changes separately from changes to query-derived associations."""
from collections import defaultdict,Counter
from multimodal import identity
import json

def conflicts(events):
    groups=defaultdict(list)
    for row in events:groups[identity(row)].append(row)
    flags={}
    for key,rows in groups.items():
        if len(rows)<2:continue
        fields=[f for f in ('title','published_at','codes','scope','language') if len({json.dumps(v.get(f),sort_keys=True) for v in rows})>1]
        if fields:flags[key]=fields
    return flags

def review(before,after):
    previous={e['id']:e for e in before}
    content=('title','summary','published_at')
    linkage=('codes','scope','language','kind')
    flags={}
    for row in after:
        k=row['id']
        if k not in previous:continue
        old=previous[k]
        a=any(old.get(f)!=row.get(f) for f in content)
        b=any(old.get(f)!=row.get(f) for f in linkage)
        if a or b:flags[k]='both' if a and b else ('content' if a else 'association_only')
    return flags,dict(Counter(flags.values()))
