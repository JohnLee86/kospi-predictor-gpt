import pandas as pd
import numpy as np
from poolgate_model import pool_score
from observation_audit import conflicts,review

def test_publication_and_linkage():
    e=dict(id='a',source='s',url='url',title='title',codes=['1'])
    other=dict(e,codes=['2'])
    assert list(conflicts([e,other]).values())==[['codes']]
    assert review([e],[other])[1]=={'association_only':1}
    assert review([e],[dict(other,title='correction')])[1]=={'both':1}
    assert not conflicts([e,dict(e,first_seen_at='new')])

def test_no_future_pool_labels():
    d=pd.date_range('2018-12-25',periods=12)
    f=pd.DataFrame(dict(date=d,end=d+pd.Timedelta(days=1),valid=True,y=np.arange(12)/100))
    for k in ['r1','r5','r20','breadth','dispersion','down','relvol']:f[k]=np.arange(12)
    p=pool_score(f)
    f.loc[f.end>='2019','y']=-1
    assert np.allclose(p,pool_score(f))
