def smooth(frame):
    """Blend only adjacent pool dates in same year. Input sorted by date."""
    assert frame.date.is_monotonic_increasing
    g=frame.groupby('code')
    prior=g.date.shift()
    day=frame.date.map({d:i for i,d in enumerate(frame.date.unique())})
    valid=(prior.dt.year==frame.date.dt.year)&(day.groupby(frame.code).diff()==1)
    return .75*frame.net+.25*g.net.shift().where(valid,frame.net)
