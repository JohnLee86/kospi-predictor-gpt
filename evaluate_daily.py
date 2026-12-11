"""Evaluate the immutable, published forecast against a dated daily OHLC bar."""
import argparse,csv,hashlib,json,re
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
from urllib.request import Request,urlopen


def fetch(code,day,out):
    url=f'https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count=5&requestType=0'
    error=''
    for _ in range(2):
        try:
            request=Request(url,headers={'User-Agent':'Mozilla/5.0'})
            with urlopen(request,timeout=25) as response: raw=response.read()
            (out/f'{code}.xml').write_bytes(raw)
            rows=[]
            for line in re.findall(r'<item data="(.*?)"',raw.decode('euc-kr',errors='replace')):
                date,opening,high,low,close,volume=line.split('|')
                rows.append({'date':f'{date[:4]}-{date[4:6]}-{date[6:]}','open':int(opening),'high':int(high),'low':int(low),'close':int(close),'volume':int(volume)})
            matched=[r for r in rows if r['date']==day]
            if len(matched)!=1:raise ValueError(f'Expected one {day} bar, found {len(matched)}')
            return code,matched[0],rows,url
        except Exception as exc:error=str(exc)
    raise RuntimeError(f'{code}: {error}')


def direction(delta):return '상승' if delta>0 else '하락' if delta<0 else '보합'


def main():
    p=argparse.ArgumentParser();p.add_argument('--date',required=True);a=p.parse_args()
    root=Path('daily_forecasts')/a.date
    source=root/'ensemble_forecast.csv';meta=json.loads((root/'ensemble_metadata.json').read_text())
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=meta['forecast_sha256']:raise ValueError('Published forecast was altered')
    with source.open() as handle:forecast=list(csv.DictReader(handle))
    if not forecast or len({r['code'] for r in forecast})!=len(forecast):raise ValueError('Expected distinct recorded forecasts')
    out=root/'evaluation';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('Existing evaluation is frozen; preserve it before making a revised version')
    rawdir=out/'raw';rawdir.mkdir(exist_ok=True)
    results={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(fetch,r['code'],a.date,rawdir) for r in forecast]
        for job in as_completed(jobs):
            code,bar,rows,url=job.result();results[code]=(bar,rows,url)
    evaluated=[];sources=[];revisions=[]
    for row in forecast:
        code=row['code'];bar,history,url=results[code]
        prev=float(row['close']);close=bar['close'];high=bar['high']
        if prev<=0 or close<=0 or high<close or bar['low']>close:raise ValueError(f'{code}: invalid bar')
        delta=close-prev;hd=high-prev
        evaluated.append({'rank':int(row['rank']),'code':code,'name':row['name'],'base_date':row['data_asof'],'base_close':prev,'evaluation_date':a.date,'today_open':bar['open'],'today_close':close,'today_high':high,'today_low':bar['low'],'close_change':delta,'close_change_pct':100*delta/prev,'close_direction':direction(delta),'high_change':hd,'high_change_pct':100*hd/prev,'high_direction':direction(hd),'volume':bar['volume']})
        for b in history:
            if b['date']==row['data_asof'] and b['close']!=prev:revisions.append({'code':code,'recorded_base':prev,'latest_provider_base':b['close']})
        sources.append({'code':code,'url':url,'raw_sha256':hashlib.sha256((rawdir/f'{code}.xml').read_bytes()).hexdigest()})
    path=out/'results.csv'
    with path.open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(evaluated[0]));writer.writeheader();writer.writerows(evaluated)
    n=len(evaluated)
    summary={'date':a.date,'base_date':forecast[0]['data_asof'],'stocks':n,'close_up':sum(r['close_change']>0 for r in evaluated),'close_flat':sum(r['close_change']==0 for r in evaluated),'close_down':sum(r['close_change']<0 for r in evaluated),'high_above_base':sum(r['high_change']>0 for r in evaluated),'high_equal_base':sum(r['high_change']==0 for r in evaluated),'high_below_base':sum(r['high_change']<0 for r in evaluated),'mean_close_change_pct':sum(r['close_change_pct'] for r in evaluated)/n,'mean_high_change_pct':sum(r['high_change_pct'] for r in evaluated)/n,'fetched_at_utc':datetime.now(timezone.utc).isoformat(),'source':'NAVER daily chart OHLC, provider values at fetch time; not a certified exchange-only settlement','forecast_sha256':digest,'results_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'baseline_revisions':revisions,'baseline_policy':'Always compare with price frozen at forecast time, never change baseline retroactively','high_note':'High above prior close is separate from original close-to-close target and is not an executable return','sources':sources}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    lines=[f'# {a.date} 종가·최고가 평가','',f'예측 당시 기록한 {forecast[0]["data_asof"]} 종가를 그대로 기준으로 삼았다. {n}종목 전부 평가했으며 결과가 나쁜 종목도 제외하지 않았다.','',f'- 종가 기준: 상승 {summary["close_up"]}개, 보합 {summary["close_flat"]}개, 하락 {summary["close_down"]}개. 상승 비율 {summary["close_up"]/n:.1%}.',f'- 고가 기준: 전일 종가 상회 {summary["high_above_base"]}개, 동일 {summary["high_equal_base"]}개, 미달 {summary["high_below_base"]}개. 상회 비율 {summary["high_above_base"]/n:.1%}.',f'- 20종목 동일가중 평균 종가 등락률: {summary["mean_close_change_pct"]:+.2f}%. 이는 전일 종가 대비 변화이며 오늘 매수한 실제 수익률이 아니다.','',
    '| 번호 | 종목 | 전일 기록 종가 | 오늘 종가 | 종가 등락률 | 오늘 최고가 | 고가 등락률(전일 대비) |','|---:|---|---:|---:|---:|---:|---:|']
    for r in evaluated:lines.append(f'| {r["rank"]} | {r["name"]} ({r["code"]}) | {r["base_close"]:,.0f} | {r["today_close"]:,} | {r["close_change_pct"]:+.2f}% ({r["close_direction"]}) | {r["today_high"]:,} | {r["high_change_pct"]:+.2f}% ({r["high_direction"]}) |')
    lines+=['','최고가 상회 여부는 원래 예측 목표(종가 상승)의 적중률과 별도다. 장중 최고가에 팔 수 있었다거나 전일 종가에 매수할 수 있었다는 뜻이 아니다.','',f'자료: 네이버 일별 시세. 조회 시각(UTC): {summary["fetched_at_utc"]}. 데이터 제공자의 조회 시점 일봉을 사용했으며, 한국거래소 정규장만의 확정 정산값을 별도 인증한 자료는 아니다. 제공자가 이후 가격을 수정할 수 있어 원문과 해시를 보관했다.','',f'최신 제공자 값과 예측 당시 전일 종가가 달라진 경우: {len(revisions)}건. 비교 기준은 예측 당시 값으로 고정.','', '[결과 CSV](results.csv) · [수집 시각·출처·검증 해시](summary.json) · [원래 예측 기록](../FORECAST.md)']
    (out/'EVALUATION.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='sources'},ensure_ascii=False,indent=2))
    print('\n'.join(lines[8:]))

if __name__=='__main__':main()
