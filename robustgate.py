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

def robust(train,y):
    m=make_pipeline(StandardScaler(),Ridge(alpha=100))
    weights=np.ones(len(train))
    for _ in range(20):
        m.fit(train,y,ridge__sample_weight=weights)
        errors=np.max(np.abs(y.to_numpy()-m.predict(train)),axis=1)
        weights=.015/np.maximum(errors,.015)
    return m

def run():
    root=Path('nightly_experiments')
    out=root/'2026-12-24_robustgate'
    d=pd.concat([pd.read_csv(root/'2026-12-23_shortfall'/(k+'.csv'),index_col='date') for k in ['validation','reused_final']])
    assert d.index.is_monotonic_increasing and d.index.is_unique
    x=features(d)
    train=x.loc[:'2021-12-20'].dropna()
    y=d.loc[train.index,['net','residual']]
    m=robust(train,y)
    threshold=train.risk.quantile(.75)
    results=[]
    for name,f in [('validation',d.loc['2022':'2023-12-31'].copy()),('reused_final',d.loc['2024':].copy())]:
        a,b=m.predict(x.loc[f.index]).T
        f['risk']=x.loc[f.index,'risk']
        high=f.risk>threshold
        f['defensive']=high
        f['estimate']=np.where(high,b,a)
        f['active']=f.estimate>0
        for suffix in ['','_hit','_tail']:
            f['chosen'+suffix]=f['net'+suffix].where(~high,f['residual'+suffix])
        f['realized']=f.chosen.where(f.active,0)
        for prior in ['2026-12-24_yearvote','2026-12-23_risk_switch']:
            prev=pd.read_csv(root/prior/(name+'.csv'),index_col='date')
            assert prev.index.equals(f.index) and np.allclose(prev.chosen,f.chosen)
            f[prior]=prev.realized
        f['base_gated']=f['2026-12-24_yearvote']
        f.to_csv(out/(name+'.csv'))
        n=len(f)
        ix=(np.random.default_rng(23).integers(n,size=(2000,(n+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:n]%n
        def ci(s):return np.quantile(s.to_numpy()[ix].mean(1),[.025,.975]).tolist()
        results.append(dict(name=name,ridge_ci=ci(f.realized-f["2026-12-23_risk_switch"]),active_days=int(f.active.sum()),best=f.realized.max(),without_best=(f.realized.sum()-f.realized.max())/(n-1),active_pool=f.pool.where(f.active,0).mean(),active_market=f.market.where(f.active,0).mean(),days=n,train_days=len(train),risk_cut=threshold,high_days=int(high.sum()),high=f.chosen[high].mean(),normal=f.chosen[~high].mean(),base=f.net.mean(),ungated=f.chosen.mean(),rank_ci=ci(f.chosen-f.net),hit=f.chosen_hit.mean(),base_hit=f.net_hit.mean(),hit_ci=ci(f.chosen_hit-f.net_hit),pool_hit=f.pool_hit.mean(),pool=f.pool.mean(),market=f.market.mean(),estimate=f.estimate.mean(),abstain=1-f.active.mean(),split=f.realized.mean(),prior_gate=f.base_gated.mean(),gate_ci=ci(f.realized-f.base_gated),pool_ci=ci(f.realized-f.pool.where(f.active,0)),market_ci=ci(f.realized-f.market.where(f.active,0)),tail=f.chosen_tail.mean(),missing=int(f.missing.sum())))
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
if __name__=='__main__':run()
