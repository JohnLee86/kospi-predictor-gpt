import numpy as np
import pandas as pd

def dominance(train):
    out=np.full(len(train),np.nan)
    y=train.y.to_numpy()
    close=(1+train.gap.to_numpy())*(1+y+.003)-1
    for idx in train.groupby('date').indices.values():
        i=idx[np.isfinite(y[idx]) & np.isfinite(close[idx])]
        if len(i)<2: continue
        wins=(y[i,None]>y[i]) & (close[i,None]>close[i])
        out[i]=wins.sum(axis=1)/(len(i)-1)
    return pd.Series(out,index=train.index)
