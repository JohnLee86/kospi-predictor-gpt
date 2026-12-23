from urllib.parse import quote

def route(label,names):
    english=label=='Global English press'
    market=english or label=='Korean market press'
    query='(Nasdaq OR "Federal Reserve" OR "AI financing")' if english else ('(코스피 OR 미국증시 OR 자금조달)' if market else '"'+names[label]+'"')
    locale='en-US&gl=US&ceid=US:en' if english else 'ko&gl=KR&ceid=KR:ko'
    url='https://news.google.com/rss/search?q='+quote(query+' when:3d')+'&hl='+locale
    return url,label if market else 'Google News index','en' if english else 'ko','press','market' if market else 'company',None if market else [label]
