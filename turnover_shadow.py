from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.linear_model import Ridge
out=Path('nightly_experiments/2026-12-19_turnover')
x=pd.read_parquet('research_data/prices.parquet').sort_values(['code','date'])
g=x.groupby('code')
for n in [1,5,20]:x['r'+str(n)]=g.close.pct_change(n,fill_method=None)
x['vol']=g.r1.transform(lambda s:s.rolling(20).std())
x['end']=g.date.shift(-1);x['y']=g.close.shift(-1)/g.open.shift(-1)-1-.003
x['up']=(g.close.shift(-1)>x.close).astype(float)
dates=pd.Series(sorted(x.date.unique()));second=dates.shift(-2).set_axis(dates);x['oo']=(g.open.shift(-2)/g.open.shift(-1)-1).where((g.date.shift(-2)==x.date.map(second)) & (g.open.shift(-1)>0) & (g.open.shift(-2)>0))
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
from turnover_math import choose,step
result=[]
for name,f in [('validation',x[(x.date>='2019')&(x.date<'2024')]),('reused_final',x[x.date>='2024'])]:
 days=sorted(f.date.unique())[:-2]
 held={k:{} for k in ('base','buffer','pool','risk')}
 rows=[]
 for day,b in f[f.date.isin(days)].groupby('date'):
    b=b.sort_values(['residual','code'],ascending=[False,True]).set_index('code')
    assert b.index.is_unique and len(b)>=200
    ret=b.oo.fillna(0).to_dict()
    order=b.index.tolist()
    row=dict(date=day,breadth=b.breadth.iloc[0],missing=b.oo.isna().sum(),bottom=b.up.iloc[200:].mean(),intraday=b.y.iloc[:100].mean(),expected=b.estimate.iloc[:100].mean())
    buffered=choose(order,held['buffer'])
    risk=choose(order,held['risk']) if row['breadth']>=.35 else []
    for k,names in [('base',order[:100]),('buffer',buffered),('pool',order),('risk',risk)]:
        row[k+'_missing']=int(b.oo.loc[names].isna().sum())
        if not names:
            row[k]=-0.0015 if held[k] else 0
            held[k]={}
            continue
        held[k],gross,fee=step(held[k],names,ret,day==days[-1])
        row[k]=gross-fee
        row[k+'_fee']=fee
        row[k+'_hit']=b.up.loc[names].mean()
    rows.append(row)
 d=pd.DataFrame(rows).set_index('date')
 d['gate']=(d.expected>0)&(d.breadth>=.35)
 d['intraday_gated']=d.intraday.where(d.gate,0)
 d.to_csv(out/(name+'.csv'))
 rng=np.random.default_rng(19)
 ix=(rng.integers(len(d),size=(2000,(len(d)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(d)]%len(d)
 def ci(v):return np.quantile(v.values[ix].mean(1),[.025,.975]).tolist()
 result.append(dict(period=name,days=len(d),missing=int(d.missing.sum()),split=d.buffer.mean(),base=d.base.mean(),pool=d.pool.mean(),buffer_fee=d.buffer_fee.mean(),base_fee=d.base_fee.mean(),hit=d.buffer_hit.mean(),base_hit=d.base_hit.mean(),pool_hit=d.pool_hit.mean(),spread=(d.buffer_hit-d.bottom).mean(),net_ci=ci(d.buffer-d.base),hit_ci=ci(d.buffer_hit-d.base_hit),pool_ci=ci(d.buffer-d.pool),weak=d.buffer[d.breadth<.35].mean(),normal=d.buffer[d.breadth>=.35].mean(),abstain=0,risk_abstain=(d.breadth<.35).mean(),risk_net=d.risk.mean(),risk_ci=ci(d.risk-d.buffer),cost40=(d.buffer-d.buffer_fee/3).mean(),missing_stress=(d.buffer-.30*d.buffer_missing/100).mean(),selected_missing=int(d.buffer_missing.sum()),gross_delta=(d.buffer+d.buffer_fee-d.base-d.base_fee).mean(),intraday_net=d.intraday.mean(),intraday_abstain=1-d.gate.mean(),intraday_gated=d.intraday_gated.mean()))
print(json.dumps(result,indent=2,allow_nan=False))
