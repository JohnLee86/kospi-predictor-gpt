from alpha63 import evaluate,adjust
import pandas as pd
import numpy as np
import json
from pathlib import Path

def local(d):
    forecast=d.adjusted.to_numpy()
    residual=(d.pool-d.pool_estimate).clip(-.03,.03).to_numpy()
    risk=d.defensive.to_numpy()
    output=forecast.copy()
    for i in range(2,len(d)):
        past=np.arange(max(0,i-253),i-1)
        same=past[risk[past]==risk[i]]
        near=same[np.argsort(abs(forecast[same]-forecast[i]),kind='stable')[:32]]
        output[i]+=residual[near].sum()/(32+len(near))
    return output

if __name__=='__main__':
    root=Path('nightly_experiments/2026-12-29_alpha63')
    out=root.with_name('2026-12-30_neighbors')
    results={}
    for name in ['validation','reused_final']:
        d=pd.read_csv(root/(name+'.csv'),index_col='date')
        assert d.index.is_monotonic_increasing and d.index.is_unique
        assert np.allclose(adjust(d),d.adjusted)
        d['candidate_net']=d.candidate.where(d['take'],0)
        d['prior']=d.adjusted
        d['adjusted']=local(d)
        d['take']=d.adjusted>0
        d.to_csv(out/(name+'.csv'))
        results[name]=dict(evaluate(d),prior_median=d.prior.median(),prior_mae=(d.candidate-d.prior).abs().mean())
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
