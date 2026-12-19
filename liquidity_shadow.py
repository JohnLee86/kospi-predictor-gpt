from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2026-12-20_liquidity')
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
from annual_window import annual_train
def score(train,frame):
    m=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=500,learning_rate=.05,l2_regularization=20,early_stopping=False,random_state=18)
    return m.fit(relative(train,cols),centered_target(train)).predict(relative(frame,cols))
x['net']=score(t,x)
x['net']-=x.groupby('date').net.transform('mean')
folds=[]
for year in range(2019,2025):
    train=annual_train(x,year)
    mask=(x.date.dt.year==year) if year<2024 else (x.date.dt.year>=2024)
    assert train.end.max()<x.loc[mask,'date'].min()
    x.loc[mask,'residual']=score(train,x.loc[mask])
    folds.append(dict(year=year,train_rows=len(train),last_label=str(train.end.max()),first_forecast=str(x.loc[mask,'date'].min())))
(out/'folds.json').write_text(json.dumps(folds,indent=2))
# Restore pool expectation from the reference model, not realized returns.
x['estimate']=x.residual-x.groupby('date').residual.transform('mean')+x.pool_estimate
from liquidity_cost import assumed_cost
x['cost']=assumed_cost(x)
x['adjusted']=x.estimate+.003-x.cost
x['realized']=x.y+.003-x.cost
res=[]
for name,f in [('validation',x[(x.date>='2019')&(x.date<'2024')]),('reused_final',x[x.date>='2024'])]:
 f=f[f.date<f.date.max()]
 d=f.groupby('date').agg(pool=('realized','mean'),pool_hit=('up','mean'),breadth=('breadth','first'),missing=('valid',lambda v:(~v).sum()))
 for k in ['estimate','adjusted']:
  rank=f.groupby('date')[k].rank(ascending=False,method='first')
  a=f[rank<=100].groupby('date')
  d[k]=a.realized.mean()
  d[k+'_fixed']=a.y.mean()
  d[k+'_hit']=a.up.mean()
  d[k+'_cost']=a.cost.mean()
  d[k+'_gate']=(a.adjusted.mean()>0)&(d.breadth>=.35)
  d[k+'_gated']=d[k].where(d[k+'_gate'],0)
 d['bottom_hit']=f[rank>200].groupby('date').up.mean()
 d.to_csv(out/(name+'.csv'))
 rng=np.random.default_rng(20)
 ix=(rng.integers(len(d),size=(2000,(len(d)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(d)]%len(d)
 def ci(v):return np.quantile(v.values[ix].mean(1),[.025,.975]).tolist()
 res.append(dict(period=name,days=len(d),missing=int(d.missing.sum()),pool=d.pool.mean(),pool_hit=d.pool_hit.mean(),base=d.estimate.mean(),base_hit=d.estimate_hit.mean(),split=d.adjusted.mean(),hit=d.adjusted_hit.mean(),spread=(d.adjusted_hit-d.bottom_hit).mean(),weak=d.adjusted[d.breadth<.35].mean(),normal=d.adjusted[d.breadth>=.35].mean(),active=int(d.adjusted_gate.sum()),abstain=1-d.adjusted_gate.mean(),gated=d.adjusted_gated.mean(),base_cost=d.estimate_cost.mean(),adjusted_cost=d.adjusted_cost.mean(),fixed_cost_delta=(d.adjusted_fixed-d.estimate_fixed).mean(),fixed_ci=ci(d.adjusted_fixed-d.estimate_fixed),hit_ci=ci(d.adjusted_hit-d.estimate_hit),net_ci=ci(d.adjusted-d.estimate),pool_ci=ci(d.adjusted-d.pool),gate_ci=ci(d.adjusted_gated-d.estimate_gated)))
print(json.dumps(res,indent=2,allow_nan=False))
