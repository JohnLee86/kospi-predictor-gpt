"""Bound repeated source stalls and retain explicit errors for skipped requests."""
import collect_context as c, time,sys
from urllib.parse import urlparse
old=c.get
start=time.monotonic()
def get(url):
 if time.monotonic()-start>32 and ('news.google' in url and 'when' in url and 'hl=ko' in url and '%22' in url or 'm.stock' in url):
  raise TimeoutError('batch time budget exceeded; missing')
 with c.urlopen(c.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=3) as response:return response.read()
c.get=get
c.main()
