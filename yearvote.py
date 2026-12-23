"""Second-stage policy using archived out-of-sample signals only."""
import numpy as np,pandas as pd,json
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def features(d):
    lag=d.market.shift(2)
    return pd.DataFrame(dict(breadth=d.breadth,shock=(d.breadth-.5).abs(),
        momentum=lag.rolling(10).mean(),risk=lag.rolling(20).std(),
        beta=d.net_beta,spread=d.net_beta-d.residual_beta,forecast=d.expected))

def votes(train,y,test,high):
    estimates={}
    for year in ('2019','2020','2021'):
        keep=~train.index.str.startswith(year)
        estimator=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(train[keep],y[keep])
        a,b=estimator.predict(test).T
        estimates['omit_'+year]=np.where(high,b,a)
    return pd.DataFrame(estimates,index=test.index)

def run():
    root=Path('nightly_experiments')
    out=root/'2026-12-24_yearvote'
    d=pd.concat([pd.read_csv(root/'2026-12-23_shortfall'/(k+'.csv'),index_col='date') for k in ['validation','reused_final']])
    assert d.index.is_monotonic_increasing and d.index.is_unique
    x=features(d)
    train=x.loc[:'2021-12-20'].dropna()
    y=d.loc[train.index,['net','residual']]
    m=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(train,y)
    threshold=train.risk.quantile(.75)
    results=[]
    for name,f in [('validation',d.loc['2022':'2023-12-31'].copy()),('reused_final',d.loc['2024':].copy())]:
        a,b=m.predict(x.loc[f.index]).T
        f['risk']=x.loc[f.index,'risk']
        high=f.risk>threshold
        f['defensive']=high
        original=np.where(high,b,a)>0
        old=pd.read_csv(root/'2026-12-23_risk_switch'/(name+'.csv'),index_col='date')
        assert old.index.equals(f.index) and np.array_equal(original,old.active)
        predictions=votes(train,y,x.loc[f.index],high)
        f=f.join(predictions)
        f['estimate']=predictions.median(axis=1)
        f['base_gated']=old.realized
        f['active']=f.estimate>0
        for suffix in ['','_hit','_tail']:
            f['chosen'+suffix]=f['net'+suffix].where(~high,f['residual'+suffix])
        f['realized']=f.chosen.where(f.active,0)
        f.to_csv(out/(name+'.csv'))
        n=len(f)
        ix=(np.random.default_rng(23).integers(n,size=(2000,(n+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:n]%n
        def ci(s):return np.quantile(s.to_numpy()[ix].mean(1),[.025,.975]).tolist()
        results.append(dict(name=name,kept=int((original&f.active).sum()),added=int((~original&f.active).sum()),by_omission={k:[int((v>0).sum()),f.chosen.where(v>0,0).mean()] for k,v in predictions.items()},active_days=int(f.active.sum()),best=f.realized.max(),without_best=(f.realized.sum()-f.realized.max())/(n-1),active_pool=f.pool.where(f.active,0).mean(),active_market=f.market.where(f.active,0).mean(),days=n,train_days=len(train),risk_cut=threshold,high_days=int(high.sum()),high=f.chosen[high].mean(),normal=f.chosen[~high].mean(),base=f.net.mean(),ungated=f.chosen.mean(),rank_ci=ci(f.chosen-f.net),hit=f.chosen_hit.mean(),base_hit=f.net_hit.mean(),hit_ci=ci(f.chosen_hit-f.net_hit),pool_hit=f.pool_hit.mean(),pool=f.pool.mean(),market=f.market.mean(),estimate=f.estimate.mean(),abstain=1-f.active.mean(),split=f.realized.mean(),prior_gate=f.base_gated.mean(),gate_ci=ci(f.realized-f.base_gated),pool_ci=ci(f.realized-f.pool.where(f.active,0)),market_ci=ci(f.realized-f.market.where(f.active,0)),tail=f.chosen_tail.mean(),missing=int(f.missing.sum())))
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
if __name__=='__main__':run()
