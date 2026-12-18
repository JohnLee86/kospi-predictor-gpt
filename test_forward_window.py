import pandas as pd,pytest
from forward_window import windows
def sample():
    start=pd.date_range('2025-01-01 22:00',periods=140,tz='UTC').repeat(100)
    return pd.DataFrame(dict(code=list(range(100))*140,target=1,regular_session_verified=True,point_in_time_data_verified=True,prediction_cutoff=start.astype(str),label_available_at=(start+pd.Timedelta(hours=8)).astype(str)))
def test_local_boundaries_and_certification():
    f=sample()
    r,(train,val)=windows(f,'2026-01-01T00:00Z')
    assert str(train.day.min())=='2025-01-02' and len(val)==2000 and str(val.day.max())<r['final_start']
    for col,v in [('regular_session_verified',False),('point_in_time_data_verified',False),('prediction_cutoff','2025-01-01 22:00'),('code',1)]:
        x=f.copy();x.loc[0,col]=v
        assert windows(x,'2026-01-01T00:00Z')[1] is None
def test_overlap():
    f=sample();f.loc[0,'label_available_at']='2025-04-01T00:00Z'
    with pytest.raises(ValueError):windows(f,'2026-01-01T00:00Z')

def test_night_ablation_synthetic(tmp_path,monkeypatch):
    from ops_runner import night
    import json
    monkeypatch.chdir(tmp_path)
    (tmp_path/'ops_history').mkdir()
    f=sample()
    f['target']=f.code%2
    f['news_text']='synthetic news'
    f['news_count']=1
    f['r1']=(f.code%7)/100
    f['financial_available']=True
    f.to_json(tmp_path/'ops_history'/'fixture.json',orient='records')
    night('2026-12-18')
    r=json.loads(next(tmp_path.glob('nightly_experiments/*/experiment.json')).read_text())
    assert r['status']=='validation_only_final_unscored' and not r['auto_promoted']
    assert 'without_news_accuracy' in r
