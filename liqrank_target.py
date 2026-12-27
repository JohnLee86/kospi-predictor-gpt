def within(train):
    day=train.groupby('date').liq
    group=((day.rank(method='first')-1)*5/day.transform('size')).astype(int)
    return train.groupby(['date',group]).y.rank(pct=True,method='average')
