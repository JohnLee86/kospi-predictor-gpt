def percentile(train):
    return train.groupby('date').y.rank(pct=True,method='average')
