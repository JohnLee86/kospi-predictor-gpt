from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2026-12-16_breadth')
x=pd.read_parquet('research_data/prices.parquet').sort_values(['code','date'])
g=x.groupby('code')
for n in [1,5,20]:x['r'+str(n)]=g.close.pct_change(n,fill_method=None)
x['vol']=g.r1.transform(lambda s:s.rolling(20).std())
x['end']=g.date.shift(-1);x['y']=g.close.shift(-1)/g.open.shift(-1)-1-.003
x['liq']=x.close*x.volume
x=x.replace([np.inf,-np.inf],np.nan).dropna(subset=['vol','r20','r5','r1'])
x=x[x.liq>1e9].sort_values(['date','liq'],ascending=[True,False]).groupby('date').head(300).copy()
x['breadth']=(x.r1>0).groupby(x.date).transform('mean')
x['stress']=x.vol*(1-x.breadth)
x=x[x.end.eq(x.date.map(pd.Series(sorted(x.date.unique()),index=sorted(x.date.unique())).shift(-1))) & x.y.notna()].copy()
cols=['r1','r5','r20','vol','breadth','stress']
t=x[x.end<'2019'];m=Ridge(alpha=10).fit(t[cols],t.y.clip(-.3,.3))
res=[]
for name,f in [('validation',x[(x.date>='2019')&(x.end<'2024')]),('reused_final',x[x.date>='2024'])]:
 f=f.copy();f['score']=m.predict(f[cols]);f['rank']=f.groupby('date').score.rank(ascending=False,method='first')
 d=f.groupby('date').agg(pool=('y','mean'),breadth=('breadth','first'))
 a=f[f['rank']<=100].groupby('date');d['top']=a.y.mean();d['expected']=a.score.mean()
 d['bottom']=f[f['rank']>200].groupby('date').y.mean()
 d['trade']=(d.breadth>=.35)&(d.expected>0);d['gated']=d.top.where(d.trade,0)
 d.to_csv(out/(name+'.csv'))
 delta=(d.top-d.pool).values;rng=np.random.default_rng(16);ix=(rng.integers(len(d),size=(2000,(len(d)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(d)]%len(d)
 res.append(dict(split=name,days=len(d),net=d.top.mean(),pool=d.pool.mean(),spread=(d.top-d.bottom).mean(),weak=d.top[d.breadth<.35].mean(),normal=d.top[d.breadth>=.35].mean(),abstain=1-d.trade.mean(),gated=d.gated.mean(),ci=np.quantile(delta[ix].mean(1),[.025,.975]).tolist()))
print(json.dumps(res,indent=2,allow_nan=False))
