import numpy as np
def floor_rank(train):
    close=(1+train.gap)*(1+train.y+.003)-1
    valid=close.notna() & train.y.notna()
    def rank(x):
        return x.where(valid).groupby(train.date).rank(pct=True)
    return np.minimum(rank(close),rank(train.y))
