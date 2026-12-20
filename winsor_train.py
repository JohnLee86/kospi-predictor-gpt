def clip_training(train):
    lo,hi=train.y.quantile([.01,.99])
    return train.assign(y=train.y.clip(lo,hi)),float(lo),float(hi)
