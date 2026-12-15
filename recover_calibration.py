"""Recover six monthly OOS raw scores for predeclared live calibration."""
import pandas as pd,numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import research,target70
f=target70.extra_features(research.prepare(pd.read_parquet('research_data/prices.parquet'),save=False,end='2026-12-09'));days=np.array(sorted(f.date.unique()))
for month in pd.period_range('2026-06','2026-11',freq='M'):
 dest=Path('target70_results')/f'retrospective-{month}.parquet'
 if dest.exists():continue
 cutoff=month.start_time;td=days[days<cutoff][-504:];train=f[f.eligible&(f.date>=td[0])&(f.date<cutoff)&(f.target_date<cutoff)&f.target.notna()];test=f[f.eligible&(f.date.dt.to_period('M')==month)].copy();rank={pd.Timestamp(d):i for i,d in enumerate(td)};weight=np.exp2(-(len(td)-1-train.date.map(rank).to_numpy())/126)
 m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=200,l2_regularization=20,early_stopping=False,random_state=42)
 with threadpool_limits(limits=3):m.fit(train[target70.FEATURES],train.target,sample_weight=weight);test['raw']=m.predict_proba(test[target70.FEATURES])[:,1]
 test[['date','target_date','raw','target']].to_parquet(dest,index=False);print(str(month),len(test),flush=True)
