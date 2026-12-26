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

def components(train,y,market,test):
    macro=['breadth','shock','momentum','risk']
    relative=['beta','spread','forecast','risk']
    def predict(cols,target):
        return make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(train[cols],target).predict(test[cols])
    return predict(macro,market),predict(relative,y.sub(market,axis=0))

def adjustment(error):
    return error.shift(2).rolling(60,min_periods=60).mean().fillna(0)

def fit_risk(train,market):
    from sklearn.linear_model import LogisticRegression
    target=market.lt(-.01)
    return make_pipeline(StandardScaler(),LogisticRegression(C=.05)).fit(train,target),target.mean()

def severity(train,market):
    tail=market<-.01
    model=make_pipeline(StandardScaler(),Ridge(alpha=100))
    model.fit(train.loc[tail],-market.loc[tail])
    return model,(-market.where(tail,0)).mean()

def pick_models(train,d,sign=1):
    labels=d.loc[train.index]
    pool=labels.net.where(train.risk<=train.risk.quantile(.75),labels.residual)
    pool=sign*pool
    return (*fit_risk(train,pool),*severity(train,pool))

def blocks(n):
    rng=np.random.default_rng(27)
    for starts in rng.integers(n,size=(100,(n+19)//20)):
        yield ((starts[:,None]+np.arange(20))%n).ravel()[:n]

def confidence(train,d,test):
    votes=[]
    for ix in blocks(len(train)):
        sample=train.iloc[ix]
        loss,_,amount,cap=pick_models(sample,d)
        up,_,gain,credit=pick_models(sample,d,-1)
        def value(p,m):
            return p.predict_proba(test)[:,1]*m.predict(test).clip(min=.01)
        votes.append(value(up,gain)-value(loss,amount)>=credit-cap)
    return np.mean(votes,axis=0)

def lower(train,d,test,high,correction):
    estimates=[]
    for ix in blocks(len(train)):
        sample=train.iloc[ix]
        y=d.loc[sample.index]
        market,excess=components(sample,y[['net','residual']],y.market,test)
        estimates.append(market+np.where(high,excess[:,1],excess[:,0])+correction)
    return np.quantile(estimates,.25,axis=0)

def run():
    root=Path('nightly_experiments')
    out=root/'2026-12-27_lowerquartile'
    d=pd.concat([pd.read_csv(root/'2026-12-23_shortfall'/(k+'.csv'),index_col='date') for k in ['validation','reused_final']])
    assert d.index.is_monotonic_increasing and d.index.is_unique
    x=features(d)
    train=x.loc[:'2021-12-20'].dropna()
    y=d.loc[train.index,['net','residual']]
    m=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(train,y)
    threshold=train.risk.quantile(.75)
    risk_model,limit,amount,cap=pick_models(train,d)
    upside,_,gain,credit=pick_models(train,d,-1)
    results=[]
    for name,f in [('validation',d.loc['2022':'2023-12-31'].copy()),('reused_final',d.loc['2024':].copy())]:
        market,excess=components(train,y,d.loc[train.index,'market'],x.loc[f.index])
        f['market_estimate']=market
        a,b=excess.T
        f['risk']=x.loc[f.index,'risk']
        high=f.risk>threshold
        f['defensive']=high
        f['excess_estimate']=np.where(high,b,a)
        previous=pd.read_csv(root/'2026-12-24_attribution'/(name+'.csv'),index_col='date')
        assert previous.index.equals(f.index) and np.allclose(previous.excess_estimate,f.excess_estimate)
        f['correction']=adjustment(previous.chosen-previous.market-previous.excess_estimate)
        f['excess_estimate']+=f.correction
        f['estimate']=market+f.excess_estimate
        f['loss_probability']=risk_model.predict_proba(x.loc[f.index])[:,1]
        f['expected_loss']=f.loss_probability*amount.predict(x.loc[f.index]).clip(min=.01)
        f['expected_gain']=upside.predict_proba(x.loc[f.index])[:,1]*gain.predict(x.loc[f.index]).clip(min=.01)
        f['support']=confidence(train,d,x.loc[f.index])
        f['lower']=lower(train,d,x.loc[f.index],high,f.correction.to_numpy())
        f['active']=(f.estimate>0)&(f.support>=.75)&(f.lower>0)
        for suffix in ['','_hit','_tail']:
            f['chosen'+suffix]=f['net'+suffix].where(~high,f['residual'+suffix])
        f['realized']=f.chosen.where(f.active,0)
        old=pd.read_csv(root/'2026-12-27_blockvote'/(name+'.csv'),index_col='date')
        assert old.index.equals(f.index) and np.allclose(old.chosen,f.chosen)
        f['base_gated']=old.realized
        assert np.allclose(old.estimate,f.estimate)
        assert np.array_equal(old.active,(f.estimate>0)&(f.support>=.75))
        excluded=old.active&~f.active
        f.to_csv(out/(name+'.csv'))
        n=len(f)
        ix=(np.random.default_rng(23).integers(n,size=(2000,(n+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:n]%n
        def ci(s):return np.quantile(s.to_numpy()[ix].mean(1),[.025,.975]).tolist()
        results.append(dict(name=name,tail_cut=credit-cap,added_net=f.chosen[~old.active&f.active].mean() if (~old.active&f.active).any() else None,old_pool_brier=((old.loss_probability-(f.chosen<-.01).astype(float))**2).mean(),cap=cap,added=int((~old.active&f.active).sum()),loss_mae=(f.expected_loss+f.chosen.where(f.chosen<-.01,0)).abs().mean(),limit=limit,blocked=int(excluded.sum()),blocked_net=f.chosen[excluded].mean() if excluded.any() else None,brier=((f.loss_probability-(f.chosen<-.01).astype(float))**2).mean(),constant_brier=((limit-(f.chosen<-.01).astype(float))**2).mean(),mean_correction=f.correction.mean(),error_before=(previous.chosen-previous.market-previous.excess_estimate).abs().mean(),error_after=(f.chosen-f.market-f.excess_estimate).abs().mean(),market_prediction=market.mean(),excess_prediction=f.excess_estimate.mean(),actual_excess=(f.chosen-f.market).mean(),active_days=int(f.active.sum()),best=f.realized.max(),without_best=(f.realized.sum()-f.realized.max())/(n-1),active_pool=f.pool.where(f.active,0).mean(),active_market=f.market.where(f.active,0).mean(),days=n,train_days=len(train),risk_cut=threshold,high_days=int(high.sum()),high=f.chosen[high].mean(),normal=f.chosen[~high].mean(),base=f.net.mean(),ungated=f.chosen.mean(),rank_ci=ci(f.chosen-f.net),hit=f.chosen_hit.mean(),base_hit=f.net_hit.mean(),hit_ci=ci(f.chosen_hit-f.net_hit),pool_hit=f.pool_hit.mean(),pool=f.pool.mean(),market=f.market.mean(),estimate=f.estimate.mean(),abstain=1-f.active.mean(),split=f.realized.mean(),prior_gate=f.base_gated.mean(),gate_ci=ci(f.realized-f.base_gated),pool_ci=ci(f.realized-f.pool.where(f.active,0)),market_ci=ci(f.realized-f.market.where(f.active,0)),tail=f.chosen_tail.mean(),missing=int(f.missing.sum())))
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
if __name__=='__main__':run()
