from annual_window import annual_train
import pandas as pd

def test_no_future_or_final_retraining():
    d=pd.to_datetime(['2020-12-30','2021-01-04','2023-12-29','2024-01-04'])
    x=pd.DataFrame(dict(date=d,end=d+pd.Timedelta(days=4),valid=True))
    for y in (2024,2025,2026):
        assert list(annual_train(x,y).index)==[1]
    assert annual_train(x,2021).empty
