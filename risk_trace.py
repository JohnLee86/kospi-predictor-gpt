"""Trace sensitivity of headline flags, keeping titles and links private."""
from collections import defaultdict
from multimodal import text_features,NEGATIVE,available,utc
from pathlib import Path
import json,csv,pandas as pd

def trace(events,flags,names,cutoff):
    market=[];by=defaultdict(list)
    start=utc(cutoff)-pd.Timedelta(hours=72)
    for e in events:
        if not start<=available(e)<=utc(cutoff):continue
        if e.get('published_at') and utc(e['published_at'])<start:continue
        if e['scope']=='market':market.append(e)
        else:
            for c in e['codes']:by[c].append(e)
    detail={}
    for c,name in names.items():
        if not any(e['id'] in flags for e in by[c]):continue
        original=by[c]+market
        blocked={e['id'] for e in by[c] if e['id'] in flags and name.casefold() not in e['title'].casefold()}
        if not blocked:continue
        def terms(rows):
            text=text_features(rows,c,cutoff)['news_text'].lower()
            return sorted(t for t in NEGATIVE if t in text)
        before=terms(original)
        after=terms([e for e in original if e['id'] not in blocked])
        if before!=after:
            detail[c]=dict(before=before,after=after,changed=(len(before)>=3)!=(len(after)>=3),
                affected_sources=[e['id'] for e in by[c] if e['id'] in blocked and any(t in e['title'].lower() for t in set(before)-set(after))])
    return detail

def audit_trace(run,out):
    read=lambda name:json.loads((run/name).read_text())
    names={r['code']:r['name'] for r in csv.DictReader(open('daily_forecasts/2026-12-16/ensemble_forecast.csv'))}
    result=trace(read('events.json'),read('observation_conflicts.json'),names,read('manifest.json')['observed_at'])
    (out/(run.name+'_terms.json')).write_text(json.dumps(result,ensure_ascii=False))
    return dict(changed_terms=len(result),changed_alerts=[c for c,r in result.items() if r['changed']],prior_case=result.get('180640',{}).get('changed',False))
if __name__=='__main__':
    out=Path('nightly_experiments/2026-12-21_stressrank')
    root=Path('context_data')
    runs=[root/'20261220T171120Z',Path((root/'latest_run.txt').read_text().strip())]
    summary={r.name:audit_trace(r,out) for r in set(runs)}
    (out/'risk_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
