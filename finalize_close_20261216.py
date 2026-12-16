"""Add frozen-pool/index benchmarks and retrieval provenance; never certify sessions."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from ops_runner import calendar
root=Path('daily_forecasts/2026-12-16');out=root/'selected100_evaluation';assert calendar('2026-12-16')=='2026-12-15'
s=pd.read_csv(root/'selected100.csv',dtype={'code':str});r=pd.read_csv(out/'results.csv',dtype={'code':str});p=pd.read_csv(out/'same_pool_comparison.csv',dtype={'code':str});assert len(r)==100 and set(r.code)==set(s.code) and len(p)==300
assert (r.merge(s[['code','close']],on='code').base_close==r.merge(s[['code','close']],on='code').close).all()
idx=json.loads((out/'kospi_raw.json').read_text());d={x['localTradedAt']:x for x in idx};num=lambda x:float(x.replace(',',''));market=100*(num(d['2026-12-16']['closePrice'])/num(d['2026-12-15']['closePrice'])-1)
summary=json.loads((out/'summary.json').read_text());summary.update({'market_index_change_pct':market,'market_source':'https://m.stock.naver.com/api/index/KOSPI/price','market_session_status':'provider KOSPI index; independently certified settlement not obtained','same_pool':json.loads((out/'comparison.json').read_text()),'excess_vs_index_pct_points':float(r.close_change_pct.mean()-market),'excess_vs_same_pool_pct_points':float(r.close_change_pct.mean()-p.return_pct.mean()),'abstention_rate':float(1-s.recommendation_eligible.mean()),'mean_open_close_net_30bps':float(r.open_close_net.mean()),'note':'Observed watchlist changes, not realized trading returns. KRX-only close/high unverified. No promotion.'})
(out/'supplemental_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
rows=[]
for f in sorted(out.rglob('*.xml')):rows.append({'file':str(f),'source':'https://fchart.stock.naver.com/sise.nhn?symbol='+f.stem+'&timeframe=day&count=5&requestType=0','observed_file_write_at':datetime.fromtimestamp(f.stat().st_mtime,timezone.utc).isoformat(),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
(out/'source_manifest.json').write_text(json.dumps({'retrieval_times_basis':'file mtime captured immediately after HTTP read; label_available_at in ops_history is cohort completion time','sources':rows},indent=2))
packet=json.loads((out/'email_packet.json').read_text());packet['subject']='[코스피 평가] 2026-12-16 잠정 종가 상승 30% · 고가 상회 60%';packet['html']+='<h3>비교와 한계</h3><p>코스피 지수 제공자 기준 '+f'{market:+.3f}%'+', 동일 유동성 300후보 평균 '+f'{p.return_pct.mean():+.3f}%'+'. 100종목 평균 '+f'{r.close_change_pct.mean():+.3f}%'+'. 관망율 100%입니다. 관찰명단의 가격 변화이며 실제 거래 수익률이 아닙니다.</p><p>정규장 15:30 전용 종가·고가 확인이 되지 않아 NXT·시간외 혼재 가능성을 배제하지 못합니다. 잠정 결과이며 모델 승격에 사용하지 않습니다. 누락된 아침 특징 파일은 발송된 고정 CSV의 당시 100종목 특징만 복구했습니다. 새 명단·사후 기사 특징을 만들지 않았습니다.</p>'
(out/'email_packet.json').write_text(json.dumps(packet,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
