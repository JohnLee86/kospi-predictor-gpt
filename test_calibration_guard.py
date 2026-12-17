import pandas as pd
import pytest
from calibration_guard import ensure_december,december_files

def test_window(tmp_path):
    with pytest.raises(FileNotFoundError):ensure_december(tmp_path)
    for month,p in enumerate(december_files(tmp_path),6):
        d=pd.Timestamp(2026,month,1)
        f=pd.DataFrame(dict(date=[d],target_date=[d+pd.Timedelta(days=1)],raw=[.55],target=[1]))
        f.to_parquet(p)
    assert sum(ensure_december(tmp_path).values())==6
    f['target_date']=f.date
    f.to_parquet(p)
    with pytest.raises(ValueError):ensure_december(tmp_path)
