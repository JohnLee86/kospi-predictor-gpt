"""Validation-selected calibrated probability threshold; fixed top10 capital slots."""
import json
from pathlib import Path
import joblib,numpy as np,pandas as pd
out=Path('nightly_experiments/2026-12-14_probabilitygate');out.mkdir(parents=True,exist_ok=True)
m=joblib.load('nightly_experiments/2026-12-14_calibration/isotonic.joblib')
def load(stage):
 f=pd.concat([pd.read_parquet(p) for p in sorted(Path('research_results').glob(stage+'-????-??-close_boost.parquet'))],ignore_index=True);f['date']=pd.to_datetime(f.date);f=f.dropna(subset=['target','probability']);f['calibrated']=m.predict(f.probability);f['net']=np.where((f.next_open>0)&(f.next_volume>0),f.close*(1+f.next_return)/f.next_open-1-.003,0);return f
v=load('validation');v=v[v.date>='2022-01-01'];h=load('holdout');thresholds=[0,.5,.55,.6,.65];scores={};rows=[]
def policy(f,t):
 p=f.sort_values(['date','probability','code'],ascending=[True,False,True]).groupby('date').head(10).copy();p['active']=p.calibrated>=t;p['contribution']=np.where(p.active,p.net,0)/10
 return p.groupby('date').agg(net=('contribution','sum'),active=('active','sum'))
for t in thresholds:scores[t]=float(policy(v,t).net.mean())
t=max(scores,key=scores.get)
for name,f in [('validation_2022_2023',v),('reused_final_2024_plus',h)]:
 d=policy(f,t);base=policy(f,0);delta=(d.net-base.net).to_numpy();rng=np.random.default_rng(145);ci=[]
 for _ in range(2000):
  starts=rng.integers(0,len(d),size=(len(d)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(d) for s in starts])[:len(d)];ci.append(delta[ix].mean())
 rows.append(dict(split=name,days=len(d),threshold=t,active_slots=int(d.active.sum()),abstention=float(1-d.active.sum()/(10*len(d))),net=float(d.net.mean()),baseline_net=float(base.net.mean()),paired_excess_ci95=np.quantile(ci,[.025,.975]).tolist()));d.to_csv(out/(name+'.csv'))
 f['bin']=pd.cut(f.calibrated,[0,.4,.45,.5,.55,.6,.65,1],include_lowest=True);f.groupby('bin',observed=True).agg(n=('target','size'),hit=('target','mean'),probability=('calibrated','mean'),net=('net','mean')).to_csv(out/(name+'-bins.csv'))
(out/'result.json').write_text(json.dumps(dict(experiment='calibrated_top10_probability_gate_v1',threshold=t,validation_scores=scores,results=rows,promoted=False,limitations=['Calibrator trained 2019-2021; gate chosen 2022-2023','Final already inspected, not untouched','No historical news/financial ablation','No verified market index comparison','Fixed ten capital slots; inactive slots earn zero']),indent=2));print((out/'result.json').read_text())
r=json.loads((out/'result.json').read_text())
for row in r['results']:
 x=pd.read_csv(out/(row['split']+'.csv')).net.to_numpy();rng=np.random.default_rng(145);means=[]
 for _ in range(2000):
  starts=rng.integers(0,len(x),size=(len(x)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(x) for s in starts])[:len(x)];means.append(x[ix].mean())
 row['absolute_net_ci95']=np.quantile(means,[.025,.975]).tolist()
(out/'result.json').write_text(json.dumps(r,indent=2))
