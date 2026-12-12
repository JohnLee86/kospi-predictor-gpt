"""Conservative quality flags; never delete or certify ambiguous news."""
import json,re,collections
from pathlib import Path
import pandas as pd

def audit(events):
 issues=[];groups=collections.defaultdict(list)
 for e in events:
  flags=[]
  for field in ['published_at','first_seen_at','available_at']:
   try:
    t=pd.Timestamp(e.get(field));assert not pd.isna(t) and t.tzinfo is not None
   except Exception:flags.append('invalid_or_unknown_timezone:'+field)
  if re.search('정정|수정|correction',e.get('title',''),re.I):flags.append('possible_correction')
  if e.get('scope')=='company' and not e.get('codes'):flags.append('unlinked_company')
  title=re.sub(r'\W+','',e.get('title','').casefold());groups[title].append(e.get('id',e.get('url')))
  if flags:issues.append({'id':e.get('id'),'flags':flags})
 return {'event_count':len(events),'issues':issues,'normalized_title_duplicate_groups':[v for k,v in groups.items() if k and len(v)>1],'unverified':['cross_language_translation_duplicates','spam','semantic_company_identity'],'policy':'Flags only; preserve original events and first_seen. No clean-data certification.'}
if __name__=='__main__':
 p=sorted(Path('context_data').glob('*/events.json'))[-1];r=audit(json.loads(p.read_text()));r['collection_manifest']=json.loads((p.parent/'manifest.json').read_text());Path('nightly_experiments/2026-12-12_tail2200/quality.json').write_text(json.dumps(r,ensure_ascii=False,indent=2));print(r['event_count'])
