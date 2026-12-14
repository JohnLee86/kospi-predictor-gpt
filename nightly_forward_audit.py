"""Audit forward cohort; never train on uncertified labels or a single day."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from multimodal import can_promote
out=Path('nightly_experiments/2026-12-14_forwardaudit');out.mkdir(parents=True,exist_ok=True)
f=pd.read_json('ops_history/2026-12-14.json',dtype={'code':str});assert len(f)==100 and not f.code.duplicated().any()
cut=pd.to_datetime(f.prediction_cutoff,utc=True);label=pd.to_datetime(f.label_available_at,utc=True);assert (label>cut).all()
f['news_bucket']=pd.cut(f.news_count,[-1,0,5,20,10000],labels=['none','1-5','6-20','21+']);f['risk_bucket']=np.where(f.global_risk_alert,'risk_alert','no_alert')
tables=[]
for col in ['news_bucket','risk_bucket']:
 g=f.groupby(col,observed=True).agg(n=('target','size'),hit=('target','mean'),net=('open_close_net','mean'),eligible=('recommendation_eligible','sum'));g['group_type']=col;g.reset_index().rename(columns={col:'group'}).to_csv(out/(col+'.csv'),index=False)
f[['code','prediction_cutoff','label_available_at','target','open_close_net','news_count','news_negative_flags','global_risk_alert','recommendation_eligible','regular_session_verified']].to_csv(out/'cohort.csv',index=False)
certified=f.regular_session_verified.fillna(False).astype(bool);dates=cut.dt.date.nunique()
result={'experiment':'certified_forward_cohort_and_news_risk_stratification_v1','rows':len(f),'prediction_days':dates,'certified_labels':int(certified.sum()),'training_attempt_status':'blocked_insufficient_certified_days','required_days':120,'paired_news_ablation':'not trainable; do not fabricate','can_promote':can_promote({}),'limits':['Single prediction day; no meaningful date-block CI','Provider daily labels not regular-session certified','Groups descriptive, not causal or out-of-time performance','No licensed historical archive obtained'],'next_morning_summary':'Forward cohort audit blocks uncertified labels; one-day news risk groups are diagnostic only; baseline retained'}
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
