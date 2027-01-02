from gapbound import calibrate as prior
from alpha63 import evaluate
from pathlib import Path
import json
import numpy as np
import pandas as pd

def calibrate(d):
    # Shrink gross forecast toward zero before deducting round-trip cost.
    x=d.candidate_estimate+.003
    y=(d.candidate+.003).clip(-.03,.03)
    def hist(z):
        return z.groupby(d.defensive).transform(lambda v:v.shift(2).rolling(126,min_periods=30).sum())
    ratio=((hist(x*y)+.001)/(hist(x*x)+.001)).clip(0,1).fillna(1)
    return x*ratio-.003
if __name__=='__main__':
    root=Path('nightly_experiments/2027-01-01_softcash')
    out=root.with_name('2027-01-03_reliability')
    results=[]
    for name in ['validation','reused_final']:
        d=pd.read_csv(root/(name+'.csv'),index_col='date')
        assert d.index.is_monotonic_increasing and d.index.is_unique
        assert np.allclose(d.candidate_net,d.candidate.where(d.active,0))
        d['active']=prior(d)>0
        d['candidate_net']=d.candidate.where(d.active,0)
        assert np.allclose(prior(d),pd.read_csv(root.with_name('2027-01-02_gapbound')/(name+'.csv')).adjusted)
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
