def centered_up(train):
    day=train.groupby('date').down
    group=((day.rank(method='first')-1)*5/day.transform('size')).astype(int)
    return train.up-train.groupby(['date',group]).up.transform('mean')
