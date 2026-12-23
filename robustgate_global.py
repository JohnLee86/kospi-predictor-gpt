from robustgate_route import route
from collect_context import feed,stamp,json,Path
root=Path('context_data/20261223T200204Z')
r=dict(rows=[],quarantine=[])
try:
    r['rows']=feed(*route('Global English press',{}),quarantine=r['quarantine'])
except Exception as exc:
    r['error']=str(exc)
r['observed_at']=stamp()
with (root/'english_retry.json').open('x') as f:json.dump(r,f)
print(len(r['rows']),r.get('error'))
