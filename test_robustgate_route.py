from robustgate_route import route

def test_english_market():
    r=route('Global English press',{})
    assert 'ceid=US:en' in r[0] and r[2:]==('en','press','market',None)

def test_company():
    assert route('000001',{'000001':'A'})[2:]==('ko','press','company',['000001'])
