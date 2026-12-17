"""Next-session forecast using the predeclared experimental 50:50 ensemble."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import argparse,json,hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import research
import target70
from daily_forecast import merge_recent


def main():
    p=argparse.ArgumentParser();p.add_argument('--asof',required=True);p.add_argument('--target',required=True);p.add_argument('--top',type=int,default=20);a=p.parse_args()
    asof=pd.Timestamp(a.asof);cutoff=asof.to_period('M').start_time
    root=Path('daily_forecasts')/a.target
    dest=root/'ensemble_forecast.csv'
    if dest.exists():raise FileExistsError('Forecast already frozen')
    if cutoff==pd.Timestamp('2026-12-01'):
        from calibration_guard import ensure_december
        ensure_december()
    raw=pd.read_parquet('research_data/prices.parquet')
    quotes=pd.concat([pd.read_csv(q,dtype={'code':str},parse_dates=['date']) for q in sorted((root/'recent_inputs').glob('*.csv'))],ignore_index=True)
    full,excluded=merge_recent(raw,quotes,asof)
    f=research.prepare(full,save=False,end=a.asof)
    eligible=f[(f.date==asof)&f.eligible].copy()
    sessions=sorted(f.loc[f.date<cutoff,'date'].unique())
    previous_train=f[(f.date>=sessions[-756])&(f.date<cutoff)&(f.target_date<cutoff)&f.target.notna()]
    old=research.build_model('close_boost')
    with threadpool_limits(limits=3):
        old.fit(previous_train[research.CLOSE_FEATURES],previous_train.target)
        eligible['previous_probability']=old.predict_proba(eligible[research.CLOSE_FEATURES])[:,1]
    print('base model fit',flush=True)
    f=target70.extra_features(f)
    days=np.array(sorted(f.date.unique()));train_days=days[days<cutoff][-504:]
    train=f[f.eligible&(f.date>=train_days[0])&(f.date<cutoff)&(f.target_date<cutoff)&f.target.notna()]
    test=f[(f.date==asof)&f.eligible].copy()
    ranks={pd.Timestamp(d):i for i,d in enumerate(train_days)}
    age=len(train_days)-1-train.date.map(ranks).to_numpy();weights=np.exp2(-age/126)
    from sklearn.ensemble import HistGradientBoostingClassifier
    new=HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=200,l2_regularization=20,early_stopping=False,random_state=42)
    start=cutoff-pd.DateOffset(months=6)
    files=[q for q in Path('target70_results').glob('retrospective-*.parquet') if start.to_period('M')<=pd.Period(q.stem.removeprefix('retrospective-'),freq='M')<cutoff.to_period('M')]
    history=pd.concat([pd.read_parquet(q)[['date','target_date','raw','target']] for q in sorted(files)],ignore_index=True)
    with threadpool_limits(limits=3):
        new.fit(train[target70.FEATURES],train.target,sample_weight=weights)
        raw_new=new.predict_proba(test[target70.FEATURES])[:,1]
        test['new_probability'],ncal,last_cal=target70.calibrate(history,raw_new,cutoff)
    test=test.merge(eligible[['code','previous_probability']],on='code',validate='one_to_one')
    test['ensemble_probability']=(test.new_probability+test.previous_probability)/2
    chosen=test.sort_values(['ensemble_probability','code'],ascending=[False,True]).head(a.top).copy()
    chosen['rank']=np.arange(1,len(chosen)+1);chosen['data_asof']=a.asof;chosen['forecast_date']=a.target
    chosen=chosen[['rank','code','name','data_asof','close','forecast_date','ensemble_probability','previous_probability','new_probability','r1','r5','r20','liquidity']]
    chosen.to_csv(dest,index=False,float_format='%.10f')
    metadata={'target_date':a.target,'data_asof':a.asof,'model':'experimental 50:50 monthly ensemble from TARGET70_PLAN; not promoted to default','month_model_cutoff':str(cutoff),'stock_train_last_label':str(train.target_date.max()),'close_train_last_label':str(previous_train.target_date.max()),'calibration_last_label':last_cal,'calibration_rows':ncal,'candidates':len(test),'ranking_count':len(chosen),'above50_count':int((chosen.ensemble_probability>=.5).sum()),'distinct_scores':chosen.ensemble_probability.nunique(),'top10_reused_evaluation_hit_rate':.4751048951048951,'ranking_size_accuracy_unvalidated':True,'overnight_news_and_overseas_not_inputs':True,'price_mismatch_exclusions':excluded,'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'forecast_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
    (root/'ensemble_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(json.dumps(metadata,ensure_ascii=False,indent=2),flush=True)
    print(chosen.to_string(index=False),flush=True)

if __name__=='__main__':main()
