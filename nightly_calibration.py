"""Chronological shadow calibration of saved OOS price probabilities."""
import json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss,roc_auc_score
out=Path('nightly_experiments/2026-12-14_calibration');out.mkdir(parents=True,exist_ok=True)
def load(stage):
 return pd.concat([pd.read_parquet(p) for p in sorted(Path('research_results').glob(stage+'-????-??-close_boost.parquet'))],ignore_index=True).dropna(subset=['target','probability'])
v=load('validation');h=load('holdout');v['date']=pd.to_datetime(v.date);h['date']=pd.to_datetime(h.date)
train=v[v.date<'2022-01-01'];valid=v[v.date>='2022-01-01'];m=IsotonicRegression(out_of_bounds='clip');m.fit(train.probability,train.target);joblib.dump(m,out/'isotonic.joblib');rows=[]
for name,f in [('validation_2022_2023',valid),('reused_final_2024_plus',h)]:
 f=f.copy();f['calibrated']=m.predict(f.probability);f['brier_delta']=(f.calibrated-f.target)**2-(f.probability-f.target)**2
 daily=f.groupby('date').brier_delta.mean();x=daily.to_numpy();rng=np.random.default_rng(1426);means=[]
 for _ in range(2000):
  starts=rng.integers(0,len(x),size=(len(x)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(x) for s in starts])[:len(x)];means.append(x[ix].mean())
 rows.append(dict(split=name,days=len(daily),rows=len(f),raw_brier=brier_score_loss(f.target,f.probability),calibrated_brier=brier_score_loss(f.target,f.calibrated),raw_auc=roc_auc_score(f.target,f.probability),calibrated_auc=roc_auc_score(f.target,f.calibrated),day_block_brier_difference_ci95=np.quantile(means,[.025,.975]).tolist()))
 f.groupby('date').agg(raw_mean=('probability','mean'),calibrated_mean=('calibrated','mean'),realized=('target','mean'),brier_delta=('brier_delta','mean')).to_csv(out/(name+'.csv'))
 f[['date','code','probability','calibrated','target']].to_parquet(out/(name+'-predictions.parquet'),index=False)
r=dict(experiment='isotonic_price_oos_calibration_v1',train='2019-2021',validation='2022-2023',final='2024+ reused, not untouched',results=rows,promoted=False,policy='Raw ranking retained; calibration can create ties, no new picks or returns claimed',limitations=['No verified historical news/financial ablation','No independent untouched final','No cost-return improvement evidence','Saved OOS label timestamp availability not independently verified'])
(out/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
