def consensus(frame):
    ranks=frame.groupby('date')[['net','direction']].rank(pct=True)
    return 2*ranks.net*ranks.direction/(ranks.net+ranks.direction)
