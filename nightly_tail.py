"""Select price candidate by development lower-tail daily net return."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('nightly_experiments/2026-12-12_tail2200');out.mkdir(parents=True,exist_ok=True)
v=pd.read_csv('research_results/validation-daily.csv');h=pd.read_csv('research_results/holdout-daily.csv')
scores=v.groupby('model').open_close_net.apply(lambda x:x[x<=x.quantile(.1)].mean());chosen=scores.idxmax();rows=[]
for split,f in [('development',v),('reused_final',h)]:
 d=f[f.model==chosen].sort_values('date');x=d.open_close_net.to_numpy();rng=np.random.default_rng(221212);means=[]
 for _ in range(2000):
  starts=rng.integers(0,len(x),size=(len(x)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(x) for s in starts])[:len(x)];means.append(x[ix].mean())
 rows.append(dict(split=split,model=chosen,days=len(d),net_mean=float(x.mean()),net_ci95=np.quantile(means,[.025,.975]).tolist(),worst_decile_mean=float(x[x<=np.quantile(x,.1)].mean()),hit=float(d.hit.mean()),same_pool_hit=float(d.pool_hit.mean()),auc=float(d.auc_all.mean()),abstention_rate=0))
 d.to_csv(out/(split+'-daily.csv'),index=False)
result=dict(experiment='development_daily_expected_shortfall_selection_v1',development_scores=scores.to_dict(),results=rows,promoted=False,limitations=['Reused final, not untouched','No point-in-time historical news or financial ablation','Price replay without retraining','No certified market index comparison'])
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
