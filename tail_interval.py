"""Paired moving-block interval for difference of worst 5% daily mean returns."""
import numpy as np
def interval(candidate,control,seed=21):
    a,b=np.asarray(candidate),np.asarray(control)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<20 or not np.isfinite([a,b]).all():
        raise ValueError('Need paired finite series with at least 20 dates')
    n=len(a); k=int(np.ceil(.05*n))
    rng=np.random.default_rng(seed)
    idx=(rng.integers(n,size=(2000,(n+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:n]%n
    def tail(v):return np.partition(v[idx],k-1,axis=1)[:,:k].mean(1)
    return np.quantile(tail(a)-tail(b),[.025,.975]).tolist()
