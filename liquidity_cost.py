def assumed_cost(x):
    # Sensitivity only, not an empirical estimate of spreads or tax.
    rank=x.groupby('date').liq.rank(method='average',ascending=False)
    n=x.groupby('date').liq.transform('size')
    return .002+.002*(rank-1)/(n-1).clip(lower=1)
