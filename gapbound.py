from gapblocks import calibrate as prior
from alpha63 import evaluate
from pathlib import Path
import json
import numpy as np
import pandas as pd

def calibrate(d):
    # Only credit positive adjustments beyond one historical error SE.
    error=(d.candidate-d.candidate_estimate).clip(-.03,.03)
    def uncertainty(x):
        means=x.shift(2).rolling(10).mean()
        return pd.concat([means.shift(10*k) for k in range(12)],axis=1).sem(axis=1,skipna=False)
    se=error.groupby(d.defensive).transform(uncertainty)
    delta=prior(d)-d.candidate_estimate
    return d.candidate_estimate+delta.clip(upper=0)+(delta-se).clip(lower=0).fillna(0)
if __name__=='__main__':
    root=Path('nightly_experiments/2027-01-01_softcash')
    out=root.with_name('2027-01-02_gapbound')
    results=[]
    for name in ['validation','reused_final']:
        d=pd.read_csv(root/(name+'.csv'),index_col='date')
        assert d.index.is_monotonic_increasing and d.index.is_unique
        assert np.allclose(d.candidate_net,d.candidate.where(d.active,0))
        d['active']=prior(d)>0
        d['candidate_net']=d.candidate.where(d.active,0)
        assert np.allclose(prior(d),pd.read_csv(root.with_name('2027-01-02_gapblocks')/(name+'.csv')).adjusted)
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
