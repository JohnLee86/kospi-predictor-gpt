"""Download reproducible 10-year NAVER price snapshots; resume per stock."""
import concurrent.futures as cf
import json
import re
import time
import hashlib
from pathlib import Path
from io import StringIO
import pandas as pd
import requests

START='2016-10-01'  # warmup; evaluation window starts 2016-12-09
END='2026-12-09'
ROOT=Path('research_data'); ROOT.mkdir(exist_ok=True)

def fetch(row):
    code=str(row['Code']).zfill(6)
    path=ROOT/f'{code}.csv'
    if path.exists(): return code, 'cached'
    error=''
    for attempt in range(3):
        try:
            r=requests.get(f'https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count=3500&requestType=0', timeout=35)
            r.raise_for_status()
            data=re.findall(r'<item data="(.*?)"',r.text)
            if not data: raise ValueError('empty data')
            g=pd.read_csv(StringIO('\n'.join(data)),sep='|',header=None,names=['date','open','high','low','close','volume'],dtype={'date':str})
            g['date']=pd.to_datetime(g.date,format='%Y%m%d')
            g=g[(g.date>=START)&(g.date<=END)]
            if g.empty: raise ValueError('no data in window')
            g['code'],g['name']=code,row['Name']
            g.to_csv(path,index=False)
            return code,'ok'
        except Exception as exc:
            error=str(exc)
    return code,error

def main():
    if not Path('listing.csv').exists():
        import FinanceDataReader as fdr
        fdr.StockListing('KOSPI').to_csv('listing.csv',index=False)
    listing=pd.read_csv('listing.csv',dtype={'Code':str})
    listing.to_csv(ROOT/'universe.csv',index=False)
    failures=[]
    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        jobs=[pool.submit(fetch,row) for row in listing.to_dict('records')]
        for n,future in enumerate(cf.as_completed(jobs),1):
            code,status=future.result()
            if status not in ('ok','cached'): failures.append({'code':code,'error':status})
            if n%50==0 or n==len(jobs): print(f'{n}/{len(jobs)} completed; failures={len(failures)}',flush=True)
    files=sorted(p for p in ROOT.glob('*.csv') if p.name!='universe.csv')
    frames=[pd.read_csv(p,dtype={'code':str},parse_dates=['date']) for p in files]
    all_prices=pd.concat(frames,ignore_index=True)
    all_prices.to_parquet(ROOT/'prices.parquet',index=False)
    metadata={'source':'NAVER fchart daily XML','start':START,'end':END,'universe':'KOSPI current listing 2026-12-09, including preferred shares','requested_stocks':len(listing),'downloaded_stocks':len(files),'rows':len(all_prices),'min_date':str(all_prices.date.min()),'max_date':str(all_prices.date.max()),'failures':failures,'sha256':hashlib.sha256((ROOT/'prices.parquet').read_bytes()).hexdigest(),'survivorship_bias':True}
    (ROOT/'manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(json.dumps(metadata,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': main()
