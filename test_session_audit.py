from session_audit import changes

def test_revision():
    old=[dict(id='a',codes=['1'],title='a')]
    new=[dict(id='a',codes=['2'],title='b'),dict(id='b')]
    assert changes(old,new)=={'a':['title','codes']}
    assert old[0]['title']=='a'
    assert changes(old,old)=={}
