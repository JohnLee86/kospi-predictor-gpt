def stratify(x):
    day=x.groupby('date').beta
    bucket=((day.rank(method='first')-1)*5/day.transform('size')).astype(int)
    return -x.groupby(['date',bucket]).residual.rank(method='first',ascending=False)
