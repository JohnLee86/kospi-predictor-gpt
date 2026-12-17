from issuer_probe import root,pairs
from dart_guard import verify_channel
from collect_context import ET,parse_date
from pathlib import Path
import json,csv
from multimodal import available
out=Path('nightly_experiments/2026-12-18_dual')
f={r['code']:r['name'] for r in csv.DictReader(open('daily_forecasts/2026-12-16/ensemble_forecast.csv'))}
registry=Path('issuer_registry.json')
reg=json.loads(registry.read_text())
status={}
events=[]
for r in json.loads((root/'probe.json').read_text()):
 c=r['code'];name=f[c];issuer={'현대차':'현대자동차'}.get(name,name)
 if 'error' in r:status[c]=r['error'];continue
 tree=ET.parse(root/(c+'.xml'))
 try:verify_channel(tree,issuer)
 except ValueError as e:status[c]=str(e);continue
 reg[c]=dict(name=name,dart_name=issuer,corp_code=pairs[c],verified_source=r['url'],verification=r['title'],observed_at=r['observed_at'])
 status[c]=r['items']
 for item in tree.findall('.//item'):
  e=dict(title=item.findtext('title'),source='DART companyRSS',codes=[c],url=item.findtext('link'),published_at=parse_date(item.findtext('pubDate')),first_seen_at=r['observed_at'],kind='company_release',language='ko',scope='company',feed_url=r['url'],summary='',text_coverage='headline_only')
  e['available_at']=available(e).isoformat();events.append(e)
registry.write_text(json.dumps(reg,ensure_ascii=False,indent=2))
(root/'verified_events.json').write_text(json.dumps(events,ensure_ascii=False))
(out/'dart.json').write_text(json.dumps(status,indent=2))
print(status,len(events))
