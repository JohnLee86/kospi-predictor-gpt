"""One delayed pass over missing Korean feeds. Keep later observations separate."""
from collect_context import feed,quote,stamp,Path,json
import csv,time
run=Path('context_data/20261223T130217Z')
names={r['code']:r['name'] for r in csv.DictReader(open('daily_forecasts/2026-12-16/ensemble_forecast.csv'))}
jobs=[e['label'] for e in json.loads((run/'manifest.json').read_text())['errors'] if e['kind']=='news']
data=[]
for label in jobs:
    market=label=='Korean market press'
    q='(코스피 OR 미국증시 OR 자금조달)' if market else '"'+names[label]+'"'
    url='https://news.google.com/rss/search?q='+quote(q+' when:3d')+'&hl=ko&gl=KR&ceid=KR:ko'
    rec=dict(label=label,rows=[],quarantine=[])
    data.append(rec)
    try:
        rec['rows']=feed(url,label if market else 'Google News index','ko','press','market' if market else 'company',None if market else [label],quarantine=rec['quarantine'])
    except Exception as exc:
        rec['error']=str(exc)
    rec['observed_at']=stamp()
    if '429' in rec.get('error',''):break
    time.sleep(2)
with (run/'late_feeds.json').open('x') as f:json.dump(data,f)
summary=dict(attempted=len(data),nonempty=sum(bool(d['rows']) for d in data),unresolved=len(jobs)-sum(bool(d['rows']) for d in data),observations=sum(len(d['rows']) for d in data),separate_unverified=True)
Path('nightly_experiments/2026-12-23_risk_switch/retry.json').write_text(json.dumps(summary))
print(summary)
