def triple(frame):
    ranks=frame.groupby('date')[['net','direction','hurdle']].rank(pct=True)
    return 3/(1/ranks).sum(axis=1,skipna=False)
