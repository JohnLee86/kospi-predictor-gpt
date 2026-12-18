from collect_context import feed,stamp
from pathlib import Path
import json
root=Path('context_data/mixed_20261219_02')
root.mkdir(exist_ok=False)
reg=json.loads(Path('issuer_registry.json').read_text())['035720']
q=[];events=[];error=None
try:events=feed(reg['verified_source'],'DART companyRSS','ko','company_release','company',['035720'],None,reg['dart_name'],q)
except Exception as exc:error=str(exc)
r=dict(checked_at=stamp(),matched=len(events),quarantined=len(q),error=error,shadow_only=True)
(root/'review.json').write_text(json.dumps(dict(r,events=events,excluded=q),ensure_ascii=False))
Path('nightly_experiments/2026-12-19_annual/mixed.json').write_text(json.dumps(r,indent=2))
print(r)
