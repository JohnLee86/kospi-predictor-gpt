from collect_context import get,stamp,ET
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
pairs={'005930':'00126380','000660':'00164779','035420':'00266961','005380':'00164742','035720':'00258801','000270':'00106641','051910':'00356370','006400':'00126362','009150':'00126371','003490':'00113526'}
root=Path('context_data/issuer_probe_1218')
def check(code):
 url='https://dart.fss.or.kr/api/companyRSS.xml?crpCd='+pairs[code]
 row=dict(url=url,code=code)
 try:
  raw=get(url);row['observed_at']=stamp();(root/(code+'.xml')).write_bytes(raw)
  tree=ET.fromstring(raw);row.update(title=tree.findtext('./channel/title'),items=len(tree.findall('.//item')))
 except Exception as exc:row.update(error=str(exc),observed_at=stamp())
 return row
if __name__=='__main__':
 root.mkdir(parents=True,exist_ok=True)
 with ThreadPoolExecutor(3) as pool:rows=list(pool.map(check,pairs))
 (root/'probe.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
 for r in rows:print(r['code'],r.get('title'),r.get('items'),r.get('error'))
