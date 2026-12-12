"""Fit lagged daily return gate; no realized current outcomes enter features."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
out=Path('nightly_experiments/2026-12-13_returngate');out.mkdir(parents=True,exist_ok=True)
v=pd.read_csv('research_results/validation-daily.csv');h=pd.read_csv('research_results/holdout-daily.csv');d=pd.concat([v,h]);d=d[d.model=='close_boost'].sort_values('date').copy()
# Previous realized daily pool breadth/net-return become available before next daily prediction.
for c in ['pool_hit','open_close_net','auc_all']:
 d[c+'_lag']=d[c].shift(1);d[c+'_mean20']=d[c].shift(1).rolling(20,min_periods=20).mean()
cols=[c for c in d if c.endswith('_lag') or c.endswith('_mean20')];d['source_date']=d.date.shift(1);d=d.dropna(subset=cols)
assert (d.source_date<d.date).all()
train=d[d.date<'2022-01-01'];valid=d[(d.date>='2022-01-01')&(d.date<'2024-01-01')];final=d[d.date>='2024-01-01'];scores={};models={}
for a in [1,100,10000]:
 m=make_pipeline(StandardScaler(),Ridge(alpha=a));m.fit(train[cols],train.open_close_net);models[a]=m;p=m.predict(valid[cols]);scores[a]=float(np.where(p>0,valid.open_close_net,0).mean())
a=max(scores,key=scores.get);m=models[a]
import joblib
joblib.dump(m,out/'candidate.joblib')
rows=[]
for name,f in [('validation_2022_2023',valid),('reused_final_2024_plus',final)]:
 f=f.copy();f['expected_net']=m.predict(f[cols]);f['active']=f.expected_net>0;f['policy_net']=np.where(f.active,f.open_close_net,0);delta=(f.policy_net-f.open_close_net).to_numpy();rng=np.random.default_rng(1326);ci=[]
 for _ in range(2000):
  starts=rng.integers(0,len(f),size=(len(f)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(f) for s in starts])[:len(f)];ci.append(delta[ix].mean())
 rows.append(dict(split=name,days=len(f),active_days=int(f.active.sum()),abstention=float(1-f.active.mean()),net=float(f.policy_net.mean()),baseline_net=float(f.open_close_net.mean()),paired_excess_ci95=np.quantile(ci,[.025,.975]).tolist(),active_hit=float(f.loc[f.active,'hit'].mean()) if f.active.any() else None,active_pool_hit=float(f.loc[f.active,'pool_hit'].mean()) if f.active.any() else None,active_auc=float(f.loc[f.active,'auc_all'].mean()) if f.active.any() else None));f.to_csv(out/(name+'.csv'),index=False)
result=dict(experiment='lagged_daily_ridge_expected_return_gate_v1',train='2019-2021',validation='2022-2023',final='2024+ already inspected; retrospective',alpha=a,selection_scores=scores,features=cols,results=rows,cost=.003,promoted=False,limitations=['Daily meta-model rather than stock-level model','Historical news/financial ablation unavailable','Market proxy is same liquidity pool','Not independent untouched final','Missing verified label availability timestamps; no deployment'])
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
