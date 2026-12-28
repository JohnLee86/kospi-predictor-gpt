from pathlib import Path
import json
import numpy as np
import pandas as pd

def adjust(d):
    err=(d.candidate-d.candidate_estimate).clip(-.03,.03)
    def lag(x):
        return x.shift(2).rolling(63,min_periods=1)
    hist=err.groupby(d.defensive).transform(lambda x:lag(x).sum()/(63+lag(x).count()))
    return d.candidate_estimate+hist.fillna(0)

def evaluate(d):
    take=d.adjusted>0
    net=d.candidate.where(take,0)
    n=len(d)
    idx=(np.random.default_rng(29).integers(n,size=(2000,(n+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:n]%n
    def paired(x):
        return [x.mean(),np.quantile((net-x).values[idx].mean(1),[.025,.975]).tolist()]
    return dict(days=n,active=int(take.sum()),abstain=1-take.mean(),net=net.mean(),
        previous=paired(d.candidate_net),pool=paired(d.pool.where(take,0)),market=paired(d.market.where(take,0)),
        hit=d.candidate_hit[take].mean(),pool_hit=d.pool_hit[take].mean(),spread=d.candidate_spread[take].mean(),
        expected=d.adjusted[take].mean(),actual=d.candidate[take].mean(),
        risk_counts=d.defensive[take].value_counts().to_dict(),
        mae_before=(d.candidate-d.candidate_estimate).abs().mean(),mae_after=(d.candidate-d.adjusted).abs().mean())

if __name__=='__main__':
    root=Path('nightly_experiments/2026-12-29_downup')
    out=root.with_name('2026-12-29_bias63')
    results={}
    for name in ['validation','reused_final']:
        d=pd.read_csv(root/(name+'.csv'),index_col='date')
        assert d.index.is_monotonic_increasing and d.index.is_unique
        d['adjusted']=adjust(d)
        d['take']=d.adjusted>0
        d.to_csv(out/(name+'.csv'))
        results[name]=evaluate(d)
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
