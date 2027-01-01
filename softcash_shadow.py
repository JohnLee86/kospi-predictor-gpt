from softcash_target import softcash
from cashdom_target import cashdom
from dominance_target import dominance
from pairfloor_target import floor_rank
from scaled_target import scaled
from margin_target import margin
from jointdown_target import joint
from downup_target import centered_up as down_center
from volup_target import centered_up as vol_center
from liqup_target import centered_up
from shortfall_target import shortfall
from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2027-01-01_softcash')
x=pd.read_parquet('research_data/prices.parquet').sort_values(['code','date'])
g=x.groupby('code')
for n in [1,5,20]:x['r'+str(n)]=g.close.pct_change(n,fill_method=None)
x['market']=x.groupby('date').r1.transform('mean')
x['cross']=x.r1*x.market
x['square']=x.market**2
r=x.groupby('code')[['r1','market','cross','square']].transform(lambda z:z.rolling(60,min_periods=40).mean())
x['beta']=((r.cross-r.r1*r.market)/(r.square-r.market**2).where(lambda a:a>1e-10)).fillna(1.)
x['vol']=g.r1.transform(lambda s:s.rolling(20).std())
x["gap"]=g.open.shift(-1)/x.close-1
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
x.loc[~x.valid,"gap"]=np.nan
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
def score(train,frame,direction=False):
    m=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=7,min_samples_leaf=500,learning_rate=.05,l2_regularization=20,early_stopping=False,random_state=18)
    return m.fit(relative(train,cols),train.up-train.groupby('date').up.transform('mean') if direction else centered_target(train)).predict(relative(frame,cols))
from liqrank_target import within
from ordinal_target import percentile
folds=[]
for year in range(2019,2025):
    train=annual_train(x,year)
    mask=(x.date.dt.year==year) if year<2024 else (x.date.dt.year>=2024)
    assert train.end.max()<x.loc[mask,'date'].min()
    x.loc[mask,'residual']=score(train,x.loc[mask])
    x.loc[mask,'direction']=score(train,x.loc[mask],True)
    hurdle=train.assign(up=shortfall(train.y))
    x.loc[mask,'hurdle']=score(hurdle,x.loc[mask],True)
    wins=dominance(train)
    x.loc[mask,'cash']=score(train.assign(up=down_center(train.assign(up=cashdom(train,wins)))),x.loc[mask],True)
    x.loc[mask,'soft']=score(train.assign(up=down_center(train.assign(up=softcash(train,wins)))),x.loc[mask],True)
    x.loc[mask,'local']=score(train.assign(up=within(train)),x.loc[mask],True)
    folds.append(dict(year=year,train_rows=len(train),last_label=str(train.end.max()),first_forecast=str(x.loc[mask,'date'].min())))
(out/'folds.json').write_text(json.dumps(folds,indent=2))
# Restore pool expectation from the reference model, not realized returns.
x['estimate']=x.residual-x.groupby('date').residual.transform('mean')+x.pool_estimate
from harmonic_rank import consensus
x['net']=x.residual-x.groupby('date').residual.transform('mean')
from hurdle_rank import triple
res=[]
for name in ['validation','reused_final']:
 old=pd.read_csv('nightly_experiments/2027-01-01_cashdom/'+name+'.csv',index_col='date',parse_dates=True)
 f=x[x.date.isin(old.index)].copy()
 f['base']=consensus(f.assign(net=f.local,direction=f.cash)).where(~f.date.map(old.defensive),triple(f.assign(net=f.local,direction=f.cash)))
 f['candidate']=consensus(f.assign(net=f.local,direction=f.soft)).where(~f.date.map(old.defensive),triple(f.assign(net=f.local,direction=f.soft)))
 d=old[['active','defensive','market','pool','pool_hit','missing','estimate']].copy()
 for key in ['base','candidate']:
    rank=f.groupby('date')[key].rank(ascending=False,method='first')
    top=f[rank<=100].groupby('date')
    d[key]=top.y.mean()
    d[key+'_gap']=top.gap.mean()
    d[key+'_hit']=top.up.mean()
    d[key+'_spread']=top.up.mean()-f[rank>200].groupby('date').up.mean()
    d[key+'_net']=d[key].where(d.active,0)
    d[key+'_estimate']=top.estimate.mean()
 assert np.allclose(old.candidate,d.base) and np.allclose(old.candidate_net,d.base_net)
 d.to_csv(out/(name+'.csv'))
 n=len(d)
 ix=(np.random.default_rng(27).integers(n,size=(2000,(n+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:n]%n
 def ci(v):return np.quantile(v.values[ix].mean(1),[.025,.975]).tolist()
 res.append(dict(name=name,days=n,split=d.candidate_net.mean(),abstain=1-d.active.mean(),high=d.candidate[d.defensive].mean(),normal=d.candidate[~d.defensive].mean(),means=d.mean().to_dict(),ci={k:ci(d['candidate'+k]-d['base'+k]) for k in ['','_hit','_spread','_net']},bench={k:[d[k].where(d.active,0).mean(),ci(d.candidate_net-d[k].where(d.active,0))] for k in ['pool','market']}))
print(json.dumps(res,indent=2,allow_nan=False))
