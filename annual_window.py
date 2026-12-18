import pandas as pd

def annual_train(x,year):
    boundary=pd.Timestamp(min(year,2024),1,1)
    return x[x.valid & (x.date>=boundary-pd.DateOffset(years=3)) & (x.date<boundary) & (x.end<boundary)]
