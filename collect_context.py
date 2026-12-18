"""Collect title/summary metadata, issuer filings and financial snapshots; no API keys."""
import argparse,csv,email.utils,html,json,re,time,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen
import xml.etree.ElementTree as ET
from multimodal import store_events


_GOOGLE_LOCK=threading.Lock()
_GOOGLE_LAST=[0.0]

def get(url):
    if 'news.google.com' in url:
        with _GOOGLE_LOCK:
            wait=1.2-(time.monotonic()-_GOOGLE_LAST[0])
            if wait>0:time.sleep(wait)
            _GOOGLE_LAST[0]=time.monotonic()
    with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25) as response:return response.read()


def stamp():return datetime.now(timezone.utc).isoformat()


def parse_date(value):
    if not value:return None
    try:
        date=email.utils.parsedate_to_datetime(value)
        if date.tzinfo is None:return None
        return date.astimezone(timezone.utc).isoformat()
    except Exception:
        try:
            date=datetime.fromisoformat(value.replace('Z','+00:00'))
            return date.astimezone(timezone.utc).isoformat() if date.tzinfo else None
        except Exception:return None


def clean(value):return html.unescape(re.sub('<[^>]+>',' ',value or '')).strip()


def feed(url,source,language,kind,scope,codes=None,aliases=None,issuer=None,quarantine=None):
    raw=get(url);root=ET.fromstring(raw);seen=stamp();events=[]
    if issuer:
        from dart_guard import verify_channel
        if quarantine is None:
            verify_channel(root,issuer)
        elif root.findtext('./channel/title')!=f'DART : (유가){issuer}의 공시':
            raise ValueError('DART issuer channel mismatch')
    for item in root.findall('.//item'):
        title=clean(item.findtext('title'));link=item.findtext('link') or item.findtext('guid')
        published=parse_date(item.findtext('pubDate') or item.findtext('{http://purl.org/dc/elements/1.1/}date'))
        if issuer and quarantine is not None and (not title.startswith(f'(유가){issuer} - ') or not published or not link):
            quarantine.append(dict(title=title,url=link,published_at=published,first_seen_at=seen,feed_url=url,expected=issuer,codes=[],reason='issuer mismatch or missing timestamp/link'))
            continue
        if source=='DART' and not published:
            if quarantine is not None:
                quarantine.append(dict(title=title,url=link,published_at=None,first_seen_at=seen,feed_url=url,codes=[],reason='missing or ambiguous publication time'))
            continue
        if not title or not link:continue
        selected=list(codes or [])
        if aliases:
            if source=='DART':
                selected=[c for c,names in aliases.items() if any(title.startswith(f'(유가){name} - ') for name in names)]
            else:
                selected=[c for c,names in aliases.items() if any(name in title for name in names)]
            if not selected:continue
        publisher=item.find('source')
        events.append({'title':title,'summary':'','url':link,'source':publisher.text if publisher is not None and publisher.text else source,'feed_url':url,'language':language,'kind':kind,'scope':scope,'codes':selected,'published_at':published,'first_seen_at':seen,'text_coverage':'headline_only'})
    return events


def number(value):
    if value is None:return None
    text=str(value).replace(',','').replace('−','-').strip()
    if any(unit in text for unit in ['조','억','만']):
        matches=re.findall(r'(-?[0-9.]+)\s*(조|억|만)',text)
        if matches:return sum(float(v)*{'조':1e12,'억':1e8,'만':1e4}[unit] for v,unit in matches)
    text=re.sub(r'(원|배|%)$','',text).strip()
    try:return float(text)
    except ValueError:return None


def finance(code):
    url=f'https://m.stock.naver.com/api/stock/{code}/integration'
    raw=get(url);x=json.loads(raw);metrics={};raw_values={}
    for item in x.get('totalInfos',[]):
        key=item.get('code');raw_values[key]=item.get('value')
        val=number(item.get('value'))
        if key in ['per','pbr','eps','bps','dividendYieldRatio','marketValue'] and val is not None:metrics[key]=val
    return {'code':code,'observed_at':stamp(),'source':url,'metrics':metrics,'raw_values':raw_values,'basis':'provider current snapshot; reporting period/release timestamp not verified; never backfill into prior prediction dates'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--universe',default='daily_forecasts/2026-12-11/ensemble_forecast.csv');p.add_argument('--out',default='context_data');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    records=list(csv.DictReader(open(a.universe)))
    aliases={r['code']:[r['name']] for r in records}
    jobs=[];errors=[];events=[];financial=[];quarantine=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in records:
            query=quote('"'+row['name']+'" when:3d')
            url=f'https://news.google.com/rss/search?q={query}&hl=ko&gl=KR&ceid=KR:ko'
            jobs.append(('news',row['code'],pool.submit(feed,url,'Google News index','ko','press','company',[row['code']])))
            jobs.append(('finance',row['code'],pool.submit(finance,row['code'])))
        registry=json.loads(Path('issuer_registry.json').read_text()) if Path('issuer_registry.json').exists() else {}
        for row in records:
            entry=registry.get(row['code'])
            if entry:
                url='https://dart.fss.or.kr/api/companyRSS.xml?crpCd='+entry['corp_code']
                jobs.append(('news','DART '+row['code'],pool.submit(feed,url,'DART companyRSS','ko','company_release','company',[row['code']],None,entry.get('dart_name',entry['name']),quarantine)))
        urls=[('DART','https://dart.fss.or.kr/api/todayRSS.xml','ko','company_release','company',aliases),('NVIDIA newsroom','https://nvidianews.nvidia.com/releases.xml','en','company_release','market',None),('Global English press','https://news.google.com/rss/search?q='+quote('(Nasdaq OR "Federal Reserve" OR "AI financing") when:3d')+'&hl=en-US&gl=US&ceid=US:en','en','press','market',None),('Korean market press','https://news.google.com/rss/search?q='+quote('(코스피 OR 미국증시 OR 자금조달) when:3d')+'&hl=ko&gl=KR&ceid=KR:ko','ko','press','market',None)]
        for source,url,language,kind,scope,mapping in urls:jobs.append(('news',source,pool.submit(feed,url,source,language,kind,scope,None,mapping,None,quarantine)))
        for kind,label,future in jobs:
            try:
                result=future.result()
                if kind=='news':events.extend(result)
                else:financial.append(result)
            except Exception as exc:errors.append({'kind':kind,'label':label,'error':str(exc)})
    day=datetime.now(timezone.utc).strftime('%Y-%m-%d')
    # Immutable daily collection runs, including sparse/failed-source coverage.
    run=out/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');run.mkdir(exist_ok=False)
    from observation_audit import conflicts
    # Preserve every original source observation before the canonical upsert.
    (run/'observations.json').write_text(json.dumps(events,ensure_ascii=False))
    flags=conflicts(events)
    (run/'observation_conflicts.json').write_text(json.dumps(flags))
    accumulated=store_events(out/'events.sqlite',events)
    (run/'events.json').write_text(json.dumps(accumulated,ensure_ascii=False,indent=2))
    (run/'financial_snapshots.json').write_text(json.dumps(financial,ensure_ascii=False,indent=2))
    (run/'dart_quarantine.json').write_text(json.dumps(quarantine,ensure_ascii=False,indent=2))
    counts={'observation_conflicts':len(flags),'dart_quarantined':len(quarantine),'observed_at':stamp(),'companies':len(records),'events_seen':len(events),'unique_events_total':len(accumulated),'english_events':sum(e['language']=='en' for e in accumulated),'issuer_events':sum(e['kind']=='company_release' for e in accumulated),'issuer_registry_coverage':sum(r['code'] in registry for r in records),'financial_snapshots':len(financial),'financial_with_values':sum(bool(x['metrics']) for x in financial),'errors':errors,'historical_news_training_available':False,'warning':'These events were first observed now. They cannot be used to replay an earlier prediction as if known then.'}
    (run/'manifest.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2))
    (out/'latest_run.txt').write_text(str(run))
    print(json.dumps(counts,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
