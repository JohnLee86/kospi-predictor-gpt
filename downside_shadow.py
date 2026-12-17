from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2026-12-17_downside')
x=pd.read_parquet('research_data/prices.parquet').sort_values(['code','date'])
g=x.groupby('code')
for n in [1,5,20]:x['r'+str(n)]=g.close.pct_change(n,fill_method=None)
x['vol']=g.r1.transform(lambda s:s.rolling(20).std())
x['end']=g.date.shift(-1);x['y']=g.close.shift(-1)/g.open.shift(-1)-1-.003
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
base=['r1','r5','r20','vol','breadth','stress']
base+=['relvol','flow']
x['dispersion']=x.groupby('date').r1.transform('std')
x['down_stress']=x.down*(1-x.breadth)
cols=base+['down','down_stress','dispersion']
x=x[np.isfinite(x[cols]).all(axis=1)].copy()
t=x[x.valid & (x.end<'2019')]
for k,c in [('base',base),('split',cols)]:
 m=Ridge(alpha=10).fit(t[c],t.y.clip(-.3,.3))
 x[k]=m.predict(x[c])
 x[k+'_rank']=x.groupby('date')[k].rank(ascending=False,method='first')
res=[]
for name,f in [('validation',x[(x.date>='2019')&(x.date<'2024-01-01')]),('reused_final',x[x.date>='2024'])]:
 f=f[f.date<f.date.max()]
 d=f.groupby('date').agg(pool=('y','mean'),breadth=('breadth','first'),missing=('valid',lambda v:(~v).sum()))
 for k in ['base','split']:
  a=f[f[k+'_rank']<=100].groupby('date')
  d[k]=a.y.mean();d[k+'_expect']=a[k].mean()
 d['bottom']=f[f.split_rank>200].groupby('date').y.mean()
 d['positive']=d.split_expect>0
 d['rank_ic']=f.groupby('date').apply(lambda a:a.split.corr(a.y,method='spearman'),include_groups=False)
 d['trade']=d.positive & (d.breadth>=.35)
 d['gated']=d.split.where(d.trade,0)
 d.to_csv(out/(name+'.csv'))
 rng=np.random.default_rng(17)
 ix=(rng.integers(len(d),size=(2000,(len(d)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(d)]%len(d)
 def ci(y):return np.quantile(y.values[ix].mean(1),[.025,.975]).tolist()
 res.append(dict(period=name,days=len(d),missing=int(d.missing.sum()),pool=d.pool.mean(),base=d.base.mean(),split=d.split.mean(),rank_ic=d.rank_ic.mean(),spread=(d.split-d.bottom).mean(),weak=d.split[d.breadth<.35].mean(),normal=d.split[d.breadth>=.35].mean(),ungated_positive_mean=d.split[d.positive].mean() if d.positive.any() else None,positive_days=int(d.positive.sum()),base_positive=int((d.base_expect>0).sum()),base_positive_normal=int(((d.base_expect>0)&(d.breadth>=.35)).sum()),abstain=1-d.trade.mean(),gated=d.gated.mean(),ci_vs_base=ci(d.split-d.base),ci_vs_pool=ci(d.split-d.pool)))
print(json.dumps(res,indent=2,allow_nan=False))
