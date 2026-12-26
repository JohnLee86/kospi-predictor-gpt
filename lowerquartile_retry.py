"""One delayed pass over missing press feeds. Keep later observations separate."""
from collect_context import feed,quote,stamp,Path,json
import csv,time
from robustgate_route import route
run=Path('context_data/20261226T200755Z')
names={r['code']:r['name'] for r in csv.DictReader(open('daily_forecasts/2026-12-16/ensemble_forecast.csv'))}
jobs=[e['label'] for e in json.loads((run/'manifest.json').read_text())['errors'] if e['kind']=='news']
data=[]
for label in jobs:
    rec=dict(label=label,rows=[],quarantine=[])
    data.append(rec)
    try:
        rec['rows']=feed(*route(label,names),quarantine=rec['quarantine'])
    except Exception as exc:
        rec['error']=str(exc)
    rec['observed_at']=stamp()
    with (run/'retry_progress.jsonl').open('a') as log:print(json.dumps(rec),file=log)
    if '429' in rec.get('error',''):break
    time.sleep(2)
with (run/'late_feeds.json').open('x') as f:json.dump(data,f)
summary=dict(attempted=len(data),nonempty=sum(bool(d['rows']) for d in data),unresolved=len(jobs)-sum(bool(d['rows']) for d in data),observations=sum(len(d['rows']) for d in data),separate_unverified=True)
Path('nightly_experiments/2026-12-27_lowerquartile/retry.json').write_text(json.dumps(summary))
print(summary)
