"""Lagged market-breadth proxy abstention experiment, retrospective only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path('nightly_experiments/2026-12-12_risk');OUT.mkdir(parents=True,exist_ok=True)
v=pd.read_csv('research_results/validation-daily.csv');h=pd.read_csv('research_results/holdout-daily.csv')
d=pd.concat([v,h]);d=d[d.model=='close_boost'].sort_values('date').copy()
# pool_hit is realized NEXT-session breadth: shift it one date before using.
d['lag_breadth']=d.pool_hit.shift(1);d['signal_source_date']=d.date.shift(1)
assert (d.dropna().signal_source_date<d.dropna().date).all()
train=d[d.date<'2024-01-01'];grid=[0,.35,.45,.55,.65,.75,1.01]
scores={str(t):float(np.where(train.lag_breadth>=t,train.open_close_net,0).mean()) for t in grid}
t=float(max(scores,key=scores.get));rows=[]
for name,f in [('development',train),('reused_final',d[d.date>='2024-01-01'])]:
 mask=f.lag_breadth>=t;ret=np.where(mask,f.open_close_net,0);delta=ret-f.open_close_net.to_numpy();rng=np.random.default_rng(121202)
 ci=[]
 for _ in range(2000):
  starts=rng.integers(0,len(f),size=(len(f)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(f) for s in starts])[:len(f)];ci.append(delta[ix].mean())
 rows.append(dict(split=name,days=len(f),active_days=int(mask.sum()),abstention_rate=float(1-mask.mean()),net_per_calendar_session=float(ret.mean()),baseline_net=float(f.open_close_net.mean()),paired_excess_ci95=np.quantile(ci,[.025,.975]).tolist(),active_hit=float(f.loc[mask,'hit'].mean()) if mask.any() else None,active_pool_hit=float(f.loc[mask,'pool_hit'].mean()) if mask.any() else None,active_auc=float(f.loc[mask,'auc_all'].mean()) if mask.any() else None))
d['active']=d.lag_breadth>=t;d.to_csv(OUT/'daily.csv',index=False)
result=dict(experiment='lagged_breadth_cash_gate_v1',threshold=t,development_scores=scores,results=rows,cost=.003,promoted=False,limitation='Final reused; breadth proxy is same liquidity pool, not KOSPI index. Cash counts as zero return, not a successful prediction. No verified historical news/financial ablation. No positive-return promotion claim.')
(OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
