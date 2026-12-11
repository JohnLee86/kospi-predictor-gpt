"""Retrospective robustness experiment; previously inspected final period is not fresh."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('nightly_experiments/2026-12-11_stability');out.mkdir(exist_ok=True,parents=True)
v=pd.read_csv('research_results/validation-daily.csv');h=pd.read_csv('research_results/holdout-daily.csv')
# Freeze model selection using development only; monthly loss-tail stability objective.
v['month']=v.date.str[:7]
score=v.groupby(['model','month']).open_close_net.mean().groupby('model').quantile(.1)
model=score.idxmax()
rows=[]
for split,frame in [('validation',v),('reused_final',h)]:
 d=frame[frame.model==model].sort_values('date');x=d.open_close_net.to_numpy();rng=np.random.default_rng(121122)
 means=[]
 for _ in range(2000):
  starts=rng.integers(0,len(x),size=(len(x)+19)//20);sample=np.concatenate([x[(s+np.arange(20))%len(x)] for s in starts])[:len(x)];means.append(sample.mean())
 rows.append(dict(split=split,model=model,days=len(d),net_mean=float(x.mean()),net_ci95=np.quantile(means,[.025,.975]).tolist(),hit=float(d.hit.mean()),same_pool_hit=float(d.pool_hit.mean()),rank_auc=float(d.auc_all.mean()),abstention_rate=0,cost=.003))
result=dict(experiment='monthly_lower_decile_selection_v1',development='2019-2023',final='2024-2026 previously inspected; retrospective only',selection_scores=score.to_dict(),results=rows,promoted=False,missing=['fresh untouched final','point-in-time news ablation','certified regular-session labels','paired incumbent excess-return interval','market risk conditional model'],interpretation='Actual retrospective price-only robustness experiment; no hybrid improvement claim')
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
