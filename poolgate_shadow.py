from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2026-12-19_poolgate')
x=pd.read_parquet('research_data/prices.parquet').sort_values(['code','date'])
g=x.groupby('code')
for n in [1,5,20]:x['r'+str(n)]=g.close.pct_change(n,fill_method=None)
x['vol']=g.r1.transform(lambda s:s.rolling(20).std())
x['end']=g.date.shift(-1);x['y']=g.close.shift(-1)/g.open.shift(-1)-1-.003
x['up']=(g.close.shift(-1)>x.close).astype(float)
prior=g.volume.transform(lambda v:v.shift().rolling(20).median())
x['relvol']=np.log((1+x.volume)/(1+prior)).clip(-3,3)
x['flow']=x.r1*x.relvol
x['down']=g.r1.transform(lambda v:v.clip(upper=0).pow(2).rolling(20).mean().pow(.5))
x['liq']=x.close*x.volume
x=x.replace([np.inf,-np.inf],np.nan).dropna(subset=['vol','r20','r5','r1'])
x=x[x.liq>1e9].sort_values(['date','liq'],ascending=[True,False]).groupby('date').head(300).copy()
x['breadth']=(x.r1>0).groupby(x.date).transform('mean')
x['stress']=x.vol*(1-x.breadth)
x['valid']=x.end.eq(x.date.map(pd.Series(sorted(x.date.unique()),index=sorted(x.date.unique())).shift(-1))) & np.isfinite(x.y)
x.loc[~x.valid,'y']=np.nan
x.loc[~x.valid,'up']=np.nan
base=['r1','r5','r20','vol','breadth','stress']
base+=['relvol','flow']
x['dispersion']=x.groupby('date').r1.transform('std')
x['down_stress']=x.down*(1-x.breadth)
cols=base+['down','down_stress','dispersion']
x=x[np.isfinite(x[cols]).all(axis=1)].copy()
t=x[x.valid & (x.end<'2019')]
from relative_features import relative,centered_target
from sklearn.ensemble import HistGradientBoostingRegressor
pool=Ridge(alpha=10).fit(t[cols],t.y.clip(-.3,.3)).predict(x[cols])
x['pool_estimate']=pd.Series(pool,index=x.index).groupby(x.date).transform('mean')
from poolgate_model import pool_score
forecast=pool_score(x)
ref=x.groupby('date').pool_estimate.first()
result=[]
for name in ['validation','reused_final']:
 d=pd.read_csv(Path('nightly_experiments/2026-12-19_annual')/(name+'.csv'),parse_dates=['date'],index_col='date')
 assert d.index.is_unique and d.index.is_monotonic_increasing
 assert np.allclose(d.pool,x.groupby('date').y.mean().loc[d.index])
 d['daily_est']=forecast.loc[d.index]
 d['old_pool']=ref.loc[d.index]
 d['new_expected']=d.expected-d.old_pool+d.daily_est
 d['active']=(d.breadth>=.35)&(d.new_expected>0)
 d['new_gated']=d.residual.where(d.active,0)
 d['same_days_pool']=d.pool.where(d.active,0)
 rng=np.random.default_rng(19)
 ix=(rng.integers(len(d),size=(2000,(len(d)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(d)]%len(d)
 def ci(v):return np.quantile(v.values[ix].mean(1),[.025,.975]).tolist()
 active=d[d.active]
 result.append(dict(period=name,days=len(d),active=len(active),prior_active=int(d.trade.sum()),abstain=1-d.active.mean(),split=d.new_gated.mean(),prior=d.gated.mean(),active_net=active.residual.mean() if len(active) else None,active_pool=active.pool.mean() if len(active) else None,active_hit=active.residual_hit.mean() if len(active) else None,all_hit=d.residual_hit.mean(),all_net=d.residual.mean(),pool_hit=d.pool_hit.mean(),pool_net=d.pool.mean(),spread=(d.residual_hit-d.bottom_hit).mean(),weak=d.residual[d.breadth<.35].mean(),normal=d.residual[d.breadth>=.35].mean(),gate_ci=ci(d.new_gated-d.gated),pool_ci=ci(d.new_gated-d.same_days_pool),mae=(d.daily_est-d.pool).abs().mean(),prior_mae=(d.old_pool-d.pool).abs().mean()))
 d[['daily_est','old_pool','new_expected','active','new_gated','same_days_pool']].to_csv(out/(name+'.csv'))
print(json.dumps(result,indent=2,allow_nan=False))
