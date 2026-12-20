"""Separate market-wide text effects from individual company ambiguity."""
from conflict_impact import compare
from collections import Counter

def measure(events,flags,codes,cutoff):
    summary={}
    detail={}
    for scope in ['company','market']:
        ids={e['id'] for e in events if e['id'] in flags and e['scope']==scope}
        # Only pass recently relevant events into the comparison.
        from multimodal import utc,available
        import pandas as pd
        start=utc(cutoff)-pd.Timedelta(hours=72)
        valid=[e for e in events if start<=available(e)<=utc(cutoff)]
        rows=compare(valid,ids,codes,cutoff)
        detail[scope]=rows
        summary[scope]=dict(conflicts=len(ids),changed=sum(x['text_changed'] for x in rows),
                            fewer=sum(x['before']>x['after'] for x in rows),
                            risk_changed=sum(x['risk_changed'] for x in rows))
    return summary,detail
