from downup_target import centered_up as down_center
from volup_target import centered_up as vol_center
from liqup_target import centered_up
from shortfall_target import shortfall
from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2026-12-29_downup')
x=pd.read_parquet('research_data/prices.parquet').sort_values(['code','date'])
g=x.groupby('code')
for n in [1,5,20]:x['r'+str(n)]=g.close.pct_change(n,fill_method=None)
x['market']=x.groupby('date').r1.transform('mean')
x['cross']=x.r1*x.market
x['square']=x.market**2
r=x.groupby('code')[['r1','market','cross','square']].transform(lambda z:z.rolling(60,min_periods=40).mean())
x['beta']=((r.cross-r.r1*r.market)/(r.square-r.market**2).where(lambda a:a>1e-10)).fillna(1.)
x['vol']=g.r1.transform(lambda s:s.rolling(20).std())
x['end']=g.date.shift(-1);x['y']=g.close.shift(-1)/g.open.shift(-1)-1-.003
x['up']=(g.close.shift(-1)>x.close).astype(float)
# Equal-weight listed-stock proxy on the same dates with valid next bars.
next_day=pd.Series(sorted(x.date.unique()),index=sorted(x.date.unique())).shift(-1)
market=x[x.end.eq(x.date.map(next_day)) & (x.volume>0) & (g.open.shift(-1)>0) & np.isfinite(x.y)].groupby('date').y.mean()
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
x.groupby('date').pool_estimate.first().to_csv('nightly_experiments/2026-12-29_alpha63/pool.csv')
