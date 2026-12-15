"""Flag lexical issuer mismatches without deleting events or certifying semantics."""
import json,re
from pathlib import Path
import pandas as pd
from context_quality_audit import audit

def inspect(events,aliases):
 result=audit(events);suspects=[]
 for e in events:
  text=(e.get('title','')+' '+e.get('summary','')).casefold()
  if e.get('scope')=='company':
   for code in e.get('codes',[]):
    name=aliases.get(str(code))
    if name and name.casefold() not in text:suspects.append({'id':e.get('id'),'code':code,'flag':'issuer_name_absent_requires_review'})
 result['lexical_link_suspects']=suspects
 result['limits']='Name presence is insufficient for semantic identity. Translation duplicates and spam remain unverified; flags never delete observations.'
 return result

def run():
 p=Path(Path('context_data/latest_run.txt').read_text().strip())/'events.json'
 f=pd.read_csv('daily_forecasts/2026-12-15/ensemble_forecast.csv',dtype={'code':str})
 result=inspect(json.loads(p.read_text()),dict(zip(f.code,f.name)))
 out=Path('nightly_experiments/2026-12-16_twoday');out.mkdir(parents=True,exist_ok=True)
 (out/'quality.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print({'events':result['event_count'],'link_suspects':len(result['lexical_link_suspects'])})
if __name__=='__main__':run()
