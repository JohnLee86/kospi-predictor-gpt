from pathlib import Path
from version_floor import floors
from session_audit import audit
from multimodal import store_events
from collect_context import stamp
import json,shutil
out=Path('nightly_experiments/2026-12-18_dual')
root=Path('context_data')
latest=root/'latest_run.txt'
run=Path(latest.read_text().strip())
prior=root/'20261217T130206Z'
read=lambda p:json.loads(p.read_text())
manifest=read(run/'manifest.json')
assert run.name.startswith('20261217T16') or run.name.startswith('20261217T17')
assert 'supplement' not in manifest
extra=read(root/'issuer_probe_1218/verified_events.json')
seen={e['url'] for e in read(run/'events.json')}
fresh=[e for e in extra if e['url'] not in seen and e['published_at']]
events=store_events(root/'events.sqlite',fresh)
merged=root/(run.name+'_dart')
merged.mkdir()
from collect_context import finance
from concurrent.futures import ThreadPoolExecutor
def retry(code):
 try:return finance(code)
 except Exception as e:return dict(code=code,error=str(e),observed_at=stamp())
with ThreadPoolExecutor(3) as pool:retries=list(pool.map(retry,[e['label'] for e in manifest['errors'] if e['kind']=='finance']))
(merged/'retry.json').write_text(json.dumps(retries))
fin=read(run/'financial_snapshots.json')+[v for v in retries if 'metrics' in v]
(merged/'financial_snapshots.json').write_text(json.dumps(fin,ensure_ascii=False))
manifest.update(financial_snapshots=len(fin),financial_with_values=sum(bool(e['metrics']) for e in fin),attempt_errors_preserved=True)
manifest.update(supplement={'source':run.name,'verified_channels':8,'observed_items':len(extra),'added_unique_urls':len(fresh),'first_seen_preserved':True},observed_at=stamp(),unique_events_total=len(events),issuer_events=sum(e['kind']=='company_release' for e in events))
(merged/'manifest.json').write_text(json.dumps(manifest,indent=2))
(merged/'events.json').write_text(json.dumps(events,ensure_ascii=False))
audit(merged,prior,out)
times=floors((read(p/'manifest.json')['observed_at'],read(p/'events.json')) for p in [root/'20261216T200323Z',prior,run,merged])
(merged/'shadow_available.json').write_text(json.dumps(times))
latest.write_text(str(merged))
