"""Development-only model selection and paired date-block cost stress test."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('nightly_experiments/2026-12-12_cost');out.mkdir(parents=True,exist_ok=True)
v=pd.read_csv('research_results/validation-daily.csv');h=pd.read_csv('research_results/holdout-daily.csv')
# Select from pre-final validation; final has been inspected in earlier research.
selection=v.groupby('model').open_close_gross.mean();model=selection.idxmax()
rows=[];daily=[]
for split,f in [('selection_2019_2023',v),('reused_final_2024_plus',h)]:
 x=f[f.model==model].sort_values('date').copy();b=f[f.model=='v1_logit'][['date','open_close_gross']].rename(columns={'open_close_gross':'incumbent_gross'});x=x.merge(b,on='date',validate='one_to_one');delta=(x.open_close_gross-x.incumbent_gross).to_numpy();rng=np.random.default_rng(51212);ci=[]
 for _ in range(3000):
  starts=rng.integers(0,len(x),size=(len(x)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(x) for s in starts])[:len(x)];ci.append(delta[ix].mean())
 for cost in [0,.001,.003,.005]:
  rows.append(dict(split=split,model=model,cost=cost,days=len(x),net_mean=float(x.open_close_gross.mean()-cost),paired_excess_ci95=np.quantile(ci,[.025,.975]).tolist(),break_even_cost=float(x.open_close_gross.mean()),hit=float(x.hit.mean()),same_pool_hit=float(x.pool_hit.mean()),auc=float(x.auc_all.mean()),abstention_rate=0))
 x['split']=split;daily.append(x)
pd.concat(daily).to_csv(out/'daily.csv',index=False)
result=dict(experiment='development_gross_selection_cost_stress_v1',selection_scores=selection.to_dict(),rows=rows,promoted=False,limitations=['Previously inspected final is not independent','No historical point-in-time news/financial data for ablation','Same liquidity pool is not an index benchmark','Price-only replay, no new hybrid training'])
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
