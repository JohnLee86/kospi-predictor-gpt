"""Compare checkpoint versions without assigning old timestamps to revised content."""
import json, collections, re
from pathlib import Path
from context_link_audit import inspect
import pandas as pd
from multimodal import can_promote

def changes(old,events):
    index={e['id']:e for e in old}
    fields=('title','published_at','codes','source','language','scope','kind','summary')
    return {e['id']:[k for k in fields if e.get(k)!=index[e['id']].get(k)] for e in events if e['id'] in index and any(e.get(k)!=index[e['id']].get(k) for k in fields)}

def audit(run,previous,out):
    read=lambda p:json.loads(p.read_text())
    events=read(run/'events.json')
    before=read(previous/'events.json')
    manifest=read(run/'manifest.json')
    assert manifest['observed_at']>read(previous/'manifest.json')['observed_at']
    f=pd.read_csv('daily_forecasts/2026-12-16/ensemble_forecast.csv',dtype={'code':str})
    q=inspect(events,dict(zip(f.code,f.name)))
    groups=collections.defaultdict(set)
    spam=[]
    for e in events:
        if re.search(r'리딩방|수익보장|무료추천|guaranteed profit|telegram\.me',e['title'],re.I):spam.append(e['id'])
        for code in e.get('codes',[]):
            for num in re.findall(r'\d+(?:\.\d+)?%',e['title']):groups[code,str(e['published_at'])[:10],num].add(e['language'])
    q['translation_candidates']=[k for k,v in groups.items() if len(v)>1]
    q['spam_candidates']=spam
    q['changed']=changes(before,events)
    q['observed_at']=manifest['observed_at']
    q['missing_finance']=sorted(set(f.code)-{x['code'] for x in read(run/'financial_snapshots.json') if x['metrics']})
    (run/'session_flags.json').write_text(json.dumps(q,ensure_ascii=False))
    errs=manifest.pop('errors')
    err=collections.Counter((i['kind'],i['error'][:50]) for i in errs)
    result=dict(manifest=manifest,error_counts=[[k,v] for k,v in err.items()],feed_errors=[i['label'] for i in errs if i['label'] not in set(f.code)],changed=len(q['changed']),missing_finance=len(q['missing_finance']),new_ids=len({e['id'] for e in events}-{e['id'] for e in before}),links=len(q['lexical_link_suspects']),spam=len(spam),translation=len(q['translation_candidates']),flags=collections.Counter(k for i in q['issues'] for k in i['flags']),promoted=can_promote({'min_days':2,'mean_net_return':read(out/'result.json')[-1]['split']}))
    (out/'audit.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':
    audit(Path(Path('context_data/latest_run.txt').read_text().strip()),Path('context_data/20261216T130326Z'),Path('nightly_experiments/2026-12-17_session'))
