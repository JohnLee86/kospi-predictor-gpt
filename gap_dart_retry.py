from collect_context import feed,stamp,json,Path,ThreadPoolExecutor,csv
root=Path('context_data/20261219T200550Z')
reg=json.loads(Path('issuer_registry.json').read_text())
names={r['code']:[r['name']] for r in csv.DictReader(open('daily_forecasts/2026-12-16/ensemble_forecast.csv'))}
def retry(code):
 q=[]
 try:
  if code=='market':events=feed('https://dart.fss.or.kr/api/todayRSS.xml','DART','ko','company_release','company',None,names,None,q)
  else:events=feed(reg[code]['verified_source'],'DART companyRSS','ko','company_release','company',[code],None,reg[code]['dart_name'],q)
  return dict(code=code,observed_at=stamp(),events=events,quarantine=q)
 except Exception as exc:return dict(code=code,error=str(exc),observed_at=stamp())
with ThreadPoolExecutor(3) as pool:rows=list(pool.map(retry,['market']+sorted(set(reg)&set(names))))
with (root/'dart_retry.json').open('x') as f:json.dump(rows,f)
result=dict(attempted=len(rows),failed=sum('error' in r for r in rows),observations=sum(len(r.get('events',[])) for r in rows),separate_snapshot=True)
Path('nightly_experiments/2026-12-20_gap/dart_retry.json').write_text(json.dumps(result))
print(result)
