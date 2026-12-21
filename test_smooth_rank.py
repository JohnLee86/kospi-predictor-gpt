import pandas as pd
from smooth_rank import smooth

def test_no_gap_or_year_carry():
    x=pd.DataFrame(dict(code=list('aaaba'),date=pd.date_range('2022-12-31',periods=5),net=[99,2,6,3,9]))
    assert smooth(x).tolist()==[99,2,5,3,9]
    assert smooth(x.iloc[:3]).equals(smooth(x).iloc[:3])
