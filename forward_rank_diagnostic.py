"""Single-day frozen-rank discrimination diagnostic; never a promotion test."""
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score
out=Path('nightly_experiments/2026-12-15_rankdiagnostic');out.mkdir(parents=True,exist_ok=True)
root=Path('daily_forecasts/2026-12-15');f=pd.read_csv(root/'ensemble_forecast.csv',dtype={'code':str});r=pd.read_csv(root/'selected100_evaluation/same_pool_comparison.csv',dtype={'code':str});assert len(f)==300 and len(r)==300
x=f.merge(r,on='code',validate='one_to_one');assert len(x)==300;x=x.sort_values(['ensemble_probability','code'],ascending=[False,True]);x['frozen_rank']=range(1,301);x['rank_group']=((x.frozen_rank-1)//50)+1
q=x.groupby('rank_group').agg(n=('up','size'),hit=('up','mean'),equal_weight_change_pct=('return_pct','mean'),score=('ensemble_probability','mean'));q.to_csv(out/'rank_groups.csv')
s=pd.read_csv(root/'selected100.csv',dtype={'code':str});observed=set(s.code);assert observed==set(x.head(100).code)
result={'experiment':'frozen_300_rank_discrimination_v1','prediction_days':1,'n':len(x),'auc':float(roc_auc_score(x.up,x.ensemble_probability)),'spearman_score_return':float(x.ensemble_probability.corr(x.return_pct,method='spearman')),'top100_return_pct':float(x.head(100).return_pct.mean()),'remaining200_return_pct':float(x.iloc[100:].return_pct.mean()),'abstention_rate':float(1-s.recommendation_eligible.mean()),'promoted':False,'date_block_ci':'not meaningful with one prediction day','cost_after_return':'not derived from close-to-close changes; see immutable per-stock open_close_net evaluation separately','limits':['Provisional provider daily labels','Descriptive single-day diagnostic; not validated improvement','No historical news/financial ablation or independent final','No post-hoc rule applied']}
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
