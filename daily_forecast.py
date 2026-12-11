"""Freeze after-close inputs and a next-session ranking before outcomes are known."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import argparse
import concurrent.futures as cf
from datetime import datetime,timezone
from pathlib import Path
import hashlib
from io import StringIO
import json
import re
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits
import research


def get_quote(code,asof,folder):
    dest=folder/f'{code}.csv'
    if dest.exists():return pd.read_csv(dest,dtype={'code':str},parse_dates=['date']),None
    error=''
    for _ in range(2):
        try:
            r=requests.get(f'https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count=5&requestType=0',timeout=25)
            r.raise_for_status()
            lines=re.findall(r'<item data="(.*?)"',r.text)
            if not lines:raise ValueError('empty response')
            g=pd.read_csv(StringIO('\n'.join(lines)),sep='|',header=None,names=['date','open','high','low','close','volume'],dtype={'date':str})
            g['date']=pd.to_datetime(g.date,format='%Y%m%d')
            # Never allow a later session into features, even when source exposes it.
            g=g[g.date<=asof].copy();g['code']=code
            g.to_csv(dest,index=False)
            return g,None
        except Exception as exc:error=str(exc)
    return None,{'code':code,'error':error}


def merge_recent(raw,quotes,asof):
    raw=raw[raw.date<=asof].copy()
    quotes=quotes[quotes.date<=asof].copy()
    oldmax=raw.date.max()
    old=raw[raw.date==oldmax][['code','close']].rename(columns={'close':'old_close'})
    overlap=quotes[quotes.date==oldmax][['code','close']].merge(old,on='code')
    mismatched=overlap.loc[(overlap.close/overlap.old_close-1).abs()>.01,'code'].tolist()
    updates=quotes[~quotes.code.isin(mismatched)&(quotes.close>0)&(quotes.volume>=0)].copy()
    names=raw.sort_values('date').groupby('code').name.last().to_dict()
    updates['name']=updates.code.map(names)
    keep=~pd.MultiIndex.from_frame(raw[['date','code']]).isin(pd.MultiIndex.from_frame(updates[['date','code']]))
    full=pd.concat([raw.loc[keep],updates],ignore_index=True).sort_values(['code','date'])
    if full.duplicated(['code','date']).any():raise ValueError('Duplicate code/date')
    return full,mismatched


def main():
    p=argparse.ArgumentParser();p.add_argument('--asof',required=True);p.add_argument('--target',required=True);p.add_argument('--top',type=int,default=20);a=p.parse_args()
    asof=pd.Timestamp(a.asof);target=pd.Timestamp(a.target)
    if target<=asof or a.top<1:raise ValueError('Invalid target date or top count')
    root=Path('daily_forecasts')/a.target;root.mkdir(parents=True,exist_ok=True)
    if (root/'forecast.csv').exists():raise FileExistsError('Forecast already frozen; never overwrite')
    cache=Path('research_data')/f'live-{a.asof}';cache.mkdir(parents=True,exist_ok=True)
    raw=pd.read_parquet('research_data/prices.parquet')
    raw['date']=pd.to_datetime(raw.date)
    raw=raw[raw.date<=asof].copy()
    oldmax=raw.date.max()
    names=raw.sort_values('date').groupby('code').name.last().to_dict()
    codes=sorted(raw.code.unique())
    quotes=[];errors=[]
    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        futures={pool.submit(get_quote,c,asof,cache):c for c in codes}
        for i,fut in enumerate(cf.as_completed(futures),1):
            q,error=fut.result()
            if error:errors.append(error)
            else:quotes.append(q)
            if i%100==0 or i==len(codes):print(f'quotes {i}/{len(codes)} errors={len(errors)}',flush=True)
    q=pd.concat(quotes,ignore_index=True)
    full,mismatched=merge_recent(raw,q,asof)
    recent=root/'recent_inputs';recent.mkdir(exist_ok=True)
    for quote_date,group in q.groupby('date'):
        group.to_csv(recent/f'{quote_date:%Y-%m-%d}.csv',index=False)
    latest=q[q.date==asof].copy()
    latest.to_csv(root/'input_quotes.csv',index=False)
    print('building features',flush=True)
    # Default research study cutoff remains unchanged; live prediction supplies its own.
    f=research.prepare(full,save=False,end=a.asof)
    candidates=f[(f.date==asof)&f.eligible].copy()
    if len(candidates)<min(a.top,100):raise ValueError('Not enough current candidates')
    sessions=sorted(f.loc[f.date<asof,'date'].unique())[-756:]
    train=f[(f.date>=sessions[0])&(f.date<asof)&(f.target_date<=asof)&f.target.notna()]
    assert train.target_date.max()<=asof
    selected=json.loads(Path('research_results/selection.json').read_text())['selected']
    if selected!='close_boost':raise ValueError('This live runner expects retained close_boost model')
    m=research.build_model(selected)
    with threadpool_limits(limits=3):
        m.fit(train[research.CLOSE_FEATURES],train.target)
        candidates['model_probability']=m.predict_proba(candidates[research.CLOSE_FEATURES])[:,1]
    result=candidates.sort_values(['model_probability','code'],ascending=[False,True]).head(a.top).copy()
    result['forecast_date']=a.target;result['data_asof']=a.asof
    result['rank']=np.arange(1,len(result)+1)
    result=result[['rank','code','name','data_asof','close','forecast_date','model_probability','r1','r5','r20','liquidity']]
    result.to_csv(root/'forecast.csv',index=False,float_format='%.10f')
    metadata={'target_date':a.target,'data_asof':a.asof,'universe_snapshot':'KOSPI 935 stocks as of 2026-12-09; new listings lack sufficient history','requested_codes':len(codes),'quotes_on_asof':len(latest),'download_errors':errors,'overlap_price_mismatch_excluded':mismatched,'eligible_candidates':len(candidates),'train_rows':len(train),'train_last_feature':str(train.date.max()),'train_last_label':str(train.target_date.max()),'model':selected,'prior_top10_hit_rate':.4690909090909091,'number_selected':len(result),'ranking_size_accuracy_not_validated':True,'inputs':'NAVER daily OHLCV through asof; news and overnight overseas markets are not model inputs','frozen_at_utc':datetime.now(timezone.utc).isoformat(),'refreshed_overlap':'latest five available bars replace original overlap through asof; >1% overlap close changes excluded','recent_input_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(recent.glob('*.csv'))},'quote_sha256':hashlib.sha256((root/'input_quotes.csv').read_bytes()).hexdigest(),'forecast_sha256':hashlib.sha256((root/'forecast.csv').read_bytes()).hexdigest()}
    (root/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(json.dumps(metadata,ensure_ascii=False,indent=2),flush=True)
    print(result.to_string(index=False),flush=True)

if __name__=='__main__':main()
