from alpha63 import evaluate
from pathlib import Path
import json
import numpy as np
import pandas as pd

def calibrate(d):
    gap=d.candidate_gap.shift(2).rolling(5).mean().clip(-.02,.02)
    err=(d.candidate-d.candidate_estimate).clip(-.03,.03)
    def hist(x):
        return x.groupby(d.defensive).transform(lambda a:a.shift(2).rolling(126,min_periods=20).sum())
    slope=hist(gap*err)/(.0025+hist(gap**2))
    return d.candidate_estimate+(gap*slope).fillna(0)

if __name__=='__main__':
    root=Path('nightly_experiments/2027-01-01_softcash')
    out=root.with_name('2027-01-02_gaplag')
    results=[]
    for name in ['validation','reused_final']:
        d=pd.read_csv(root/(name+'.csv'),index_col='date')
        assert d.index.is_monotonic_increasing and d.index.is_unique
        assert np.allclose(d.candidate_net,d.candidate.where(d.active,0))
        d['adjusted']=calibrate(d)
        d['take']=d.adjusted>0
        d.to_csv(out/(name+'.csv'))
        r=evaluate(d)
        raw=d.candidate.where(d.candidate_estimate>0,0)
        r["paired_raw"]=evaluate(d.assign(candidate_net=raw))["previous"]
        r.update(name=name,split=r['net'],all_hit=d.candidate_hit.mean(),
                 all_spread=d.candidate_spread.mean(),prior_gap=d.candidate_gap[d.active].mean(),
                 raw_gate=d.candidate.where(d.candidate_estimate>0,0).mean(),
                 raw_count=int((d.candidate_estimate>0).sum()))
        results.append(r)
    (out/'result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
