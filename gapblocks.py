from gaplag import calibrate as prior
import pandas as pd
import numpy as np

def stable(gap,err):
    a=(gap*err).shift(2).rolling(42).sum()
    b=gap.pow(2).shift(2).rolling(42).sum()
    slope=a/(b+.0025/3)
    votes=pd.concat([slope.shift(i) for i in (0,42,84)],axis=1)
    return votes.median(axis=1).where((votes>0).all(axis=1)|(votes<0).all(axis=1),0)

def calibrate(d):
    gap=d.candidate_gap.shift(2).rolling(5).mean().clip(-.02,.02)
    err=(d.candidate-d.candidate_estimate).clip(-.03,.03)
    slope=gap.groupby(d.defensive).transform(lambda x:stable(x,err.loc[x.index]))
    return d.candidate_estimate+(gap*slope).fillna(0)
from alpha63 import evaluate
from pathlib import Path
import json
import numpy as np
import pandas as pd
if __name__=='__main__':
    root=Path('nightly_experiments/2027-01-01_softcash')
    out=root.with_name('2027-01-02_gapblocks')
    results=[]
    for name in ['validation','reused_final']:
        d=pd.read_csv(root/(name+'.csv'),index_col='date')
        assert d.index.is_monotonic_increasing and d.index.is_unique
        assert np.allclose(d.candidate_net,d.candidate.where(d.active,0))
        d['active']=prior(d)>0
        d['candidate_net']=d.candidate.where(d.active,0)
        assert np.allclose(prior(d),pd.read_csv(root.with_name('2027-01-02_gaplag')/(name+'.csv')).adjusted)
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
