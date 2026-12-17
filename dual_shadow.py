from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2026-12-18_dual')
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
x['net']=Ridge(alpha=10).fit(t[cols],t.y.clip(-.3,.3)).predict(x[cols])
x['p']=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300)).fit(t[cols],t.up).predict_proba(x[cols])[:,1]
x['dual']=x.groupby('date')[['net','p']].rank(pct=True).mean(axis=1)
res=[]
for name,f in [('validation',x[(x.date>='2019')&(x.date<'2024')]),('reused_final',x[x.date>='2024'])]:
 f=f[f.date<f.date.max()]
 d=f.groupby('date').agg(pool=('y','mean'),pool_hit=('up','mean'),breadth=('breadth','first'),missing=('valid',lambda v:(~v).sum()))
 for k in ['net','p','dual']:
  rank=f.groupby('date')[k].rank(ascending=False,method='first')
  a=f[rank<=100].groupby('date')
  d[k]=a.y.mean()
  d[k+'_hit']=a.up.mean()
 d['bottom_hit']=f[rank>200].groupby('date').up.mean()
 d['expected']=a.net.mean()
 d['trade']=(d.expected>0)&(d.breadth>=.35)
 d['gated']=d.dual.where(d.trade,0)
 d.to_csv(out/(name+'.csv'))
 rng=np.random.default_rng(18)
 ix=(rng.integers(len(d),size=(2000,(len(d)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(d)]%len(d)
 def ci(y):return np.quantile(y.values[ix].mean(1),[.025,.975]).tolist()
 res.append(dict(period=name,days=len(d),missing=int(d.missing.sum()),pool=d.pool.mean(),pool_hit=d.pool_hit.mean(),base=d.net.mean(),base_hit=d.net_hit.mean(),prob_only=d.p.mean(),prob_hit=d.p_hit.mean(),split=d.dual.mean(),dual_hit=d.dual_hit.mean(),hit_spread=(d.dual_hit-d.bottom_hit).mean(),weak=d.dual[d.breadth<.35].mean(),normal=d.dual[d.breadth>=.35].mean(),trade_days=int(d.trade.sum()),abstain=1-d.trade.mean(),gated=d.gated.mean(),hit_ci=ci(d.dual_hit-d.net_hit),net_ci=ci(d.dual-d.net),pool_ci=ci(d.dual-d.pool)))
print(json.dumps(res,indent=2,allow_nan=False))
