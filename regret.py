from alpha63 import evaluate
import pandas as pd
import numpy as np
import json
from pathlib import Path

def weight(d):
    loss=(d.candidate-d.prior).abs()-(d.candidate-d.adjusted).abs()
    gain=loss.clip(-.005,.005).groupby(d.defensive).transform(
        lambda x:x.shift(2).rolling(63,min_periods=1).sum()).fillna(0)
    return 1/(1+np.exp(-gain/.005))

if __name__=='__main__':
    root=Path('nightly_experiments/2026-12-30_neighbors')
    out=root.with_name('2026-12-30_regret')
    results={}
    for name in ['validation','reused_final']:
        d=pd.read_csv(root/(name+'.csv'),index_col='date')
        assert d.index.is_monotonic_increasing and d.index.is_unique
        assert (d['take']==(d.adjusted>0)).all()
        d['candidate_net']=d.candidate.where(d['take'],0)
        d['neighbor']=d.adjusted
        d['weight']=weight(d)
        d['adjusted']=d.prior+d.weight*(d.neighbor-d.prior)
        d['take']=d.adjusted>0
        d.to_csv(out/(name+'.csv'))
        prev=d[d.neighbor>0]
        results[name]=dict(evaluate(d),prev_gross=prev.candidate.mean()+.003,
          prev_pool=prev.pool.mean(),prev_excess=(prev.candidate-prev.pool).mean(),
          prev_gross_positive=int((prev.candidate>-.003).sum()),
          prev_net_positive=int((prev.candidate>0).sum()),mean_weight=d.weight.mean())
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
