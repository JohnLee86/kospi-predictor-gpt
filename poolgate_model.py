from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
def pool_score(frame):
    # One observation per day. Labels are never predictors.
    cols=['r1','r5','r20','breadth','dispersion','down','relvol']
    daily=frame.groupby('date')[cols].mean()
    train=frame[frame.valid & (frame.end<'2019-01-01')]
    y=train.groupby('date').y.mean().clip(-.1,.1)
    model=make_pipeline(StandardScaler(),Ridge(alpha=100))
    model.fit(daily.loc[y.index],y)
    daily['forecast']=model.predict(daily)
    return daily.forecast
