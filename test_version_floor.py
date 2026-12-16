from version_floor import floors
import pytest

def test_version_floor():
    a,b,c=['2026-12-16T0'+str(i)+':00:00+00:00' for i in range(3)]
    row=dict(id='1',title='original',published_at=a,first_seen_at=a)
    assert floors([(a,[row]),(b,[row])])['1']==a
    assert floors([(a,[row]),(b,[dict(row,codes=['x'])])])['1']==b
    assert floors([(a,[row]),(b,[dict(row,title='corrected',published_at=c)])])['1']==c
    assert floors([(a,[dict(row,published_at=None)])])['1'] is None
    with pytest.raises(ValueError):floors([(b,[row]),(a,[row])])
