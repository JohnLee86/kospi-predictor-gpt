import json,re,collections
import pandas as pd
from pathlib import Path
from context_link_audit import inspect
from multimodal import can_promote
root=Path('daily_forecasts/2026-12-16')
out=Path('nightly_experiments/2026-12-16_breadth')
run=Path(Path('context_data/latest_run.txt').read_text().strip())
assert run.name.startswith('20261216T')
events=json.loads((run/'events.json').read_text())
f=pd.read_csv(root/'ensemble_forecast.csv',dtype={'code':str})
q=inspect(events,dict(zip(f.code,f.name)))
groups=collections.defaultdict(set);spam=[]
for e in events:
 if re.search(r'리딩방|수익보장|무료추천|guaranteed profit|telegram.me',e['title'],re.I):spam.append(e['url'])
 for code in e.get('codes',[]):
  for num in re.findall(r'\d+(?:\.\d+)?%',e['title']):groups[code,str(e['published_at'])[:10],num].add(e['language'])
q['spam_candidates']=spam;q['translation_candidates']=[k for k,v in groups.items() if len(v)>1]
(run/'flags.json').write_text(json.dumps(q))
r=pd.read_csv(root/'selected100_evaluation/results.csv').merge(pd.read_csv(root/'selected100.csv')[['code','rank']])
review=dict(events=len(events),issues=len(q['issues']),links=len(q['lexical_link_suspects']),spam=len(spam),cross_language_same_code_date_pct=len(q['translation_candidates']),flags=collections.Counter(t for i in q['issues'] for t in i['flags']),worst_pct_points={k:v/100 for k,v in r.nsmallest(5,'close_change_pct').set_index('name').close_change_pct.items()},quartile_pct=r.groupby((r['rank']-1)//25).close_change_pct.mean().tolist(),promoted=can_promote({'min_days':2,'mean_net_return':-.002815}))
(out/'audit.json').write_text(json.dumps(review,ensure_ascii=False,indent=2))
print(review)
