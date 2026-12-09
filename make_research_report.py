"""Render the completed, frozen experiment into a Korean review report."""
import json
import os
from pathlib import Path
import pandas as pd

R=Path(os.environ.get('KOSPI_RESEARCH_OUT','research_results'))
NAMES={'v1_logit':'기존 8변수 로지스틱','close_logit':'종가 23변수 로지스틱','close_boost':'종가 23변수 비선형 부스팅','reversal':'당일 하락률 역순(단순 반전)'}

def pct(x): return f'{100*x:.2f}%'

def main():
    selection=json.loads((R/'selection.json').read_text());selected=selection['selected']
    val=pd.read_csv(R/'validation-summary.csv');hold=pd.read_csv(R/'holdout-summary.csv')
    yearly=pd.read_csv(R/'holdout-yearly.csv');ci=json.loads((R/'confidence.json').read_text())
    audit=json.loads((R/'data_audit.json').read_text());manifest=json.loads(Path('research_data/manifest.json').read_text())
    old=hold.set_index('model').loc['v1_logit'];new=hold.set_index('model').loc[selected]
    delta=100*(new.hit_rate-old.hit_rate)
    interval=ci['selected_vs_v1_hit_difference']
    if interval['low95']>0: verdict='최종 평가에서 기존 모델보다 적중률이 높았고, 날짜 의존성을 고려한 95% 구간도 0을 웃돌았다.'
    elif delta>0: verdict='최종 평가 적중률은 높아졌지만, 차이의 95% 구간에 0이 포함돼 개선을 확정하기 어렵다.'
    else: verdict='개선 후보가 최종 평가에서 기존 모델을 이기지 못했다. 이 결과로 모델 개선에 성공했다고 주장할 수 없다.'
    economic='양수' if new.mean_open_close_net_assumed_30bp>0 else '음수'
    lines=['# 코스피 10년 데이터 백테스트 및 모델 개선 결과','',f'기준일: 2026-12-09. 선택 모델: **{NAMES[selected]}**.','',f'**{verdict}**','',f'기존 대비 적중률 차이: **{delta:+.2f}%p**. 비용을 가정한 다음 날 시가→종가 평균 수익률은 **{economic}**다.','',
    '## 자료와 평가 구간','',f'- 수집: 현재 코스피 상장종목 {manifest["downloaded_stocks"]:,}개(우선주 포함), 일별 시세 {manifest["rows"]:,}건, 수집 실패 {len(manifest["failures"])}건.',
    '- 자료 원본: NAVER fchart 일별 OHLCV. 2016-10-04~2026-12-09 수집. 2016-12-09부터의 약 10년을 대상으로 하되 지표 계산에 필요한 초반 데이터는 학습 준비에 사용.',
    f'- 모든 지표가 계산된 실제 데이터: {audit["usable_start"][:10]}~{audit["usable_end"][:10]}, {audit["sessions"]:,}거래일, {audit["usable_rows"]:,}종목·일.',
    '- 초기 학습: 2016~2018. 후보 비교·선택: 2019~2023. 최종 평가: 2024~2026-12-08 예측, 다음 거래일 결과는 2026-12-09까지. 초기 학습 구간을 검증 성적으로 합산하지 않음.',
    '- 대상: 당일 거래량 양수, 20일 평균 종가×거래량 10억원 이상, 필요한 과거 지표가 모두 존재하는 종목. 매일 상위 10개 선정.',
    '- 학습: 매월 초, 직전 최대 756거래일. 학습 표본의 결과 날짜가 평가 월 첫날보다 이전인지 확인. 월중에는 고정 모델로 매일 순위를 갱신.',
    '- 기존 비교군도 같은 월별·756일 조건을 적용. 기존 CLI의 매일·전체 과거 재학습을 그대로 재현한 성적은 아님.','',
    '## 후보 비교 — 2019~2023','',
    '| 방법 | 평가 거래일 | 상위 10종목 상승 적중률 | 후보 전체 상승 비율 |',
    '|---|---:|---:|---:|']
    for row in val.to_dict('records'):
        lines.append(f'| {NAMES[row["model"]]} | {row["days"]:,} | {pct(row["hit_rate"])} | {pct(row["pool_hit_rate"])} |')
    lines+=['',f'선택 기준은 일별 상위 10개 적중률 평균. 개선 후보 중 {NAMES[selected]}를 선택 파일에 고정한 뒤 최종 평가를 실행했다. 이 구간 성적에는 후보 선택의 영향이 있으므로 최종 성능의 증거로 사용하지 않는다.','',
    '## 최종 미사용 구간 — 2024~2026','',
    '| 방법 | 평가 거래일 | 선정 종목·일 | 상승 적중률 | 후보 전체 상승 비율 |',
    '|---|---:|---:|---:|---:|']
    for row in hold.to_dict('records'):
        lines.append(f'| {NAMES[row["model"]]} | {row["days"]:,} | {row["picks"]:,} | {pct(row["hit_rate"])} | {pct(row["pool_hit_rate"])} |')
    lines+=['',f'기존 대비 차이의 95% 블록 부트스트랩 구간: **{100*interval["low95"]:+.2f}~{100*interval["high95"]:+.2f}%p**. 20거래일 블록, 3,000회, seed=42. 같은 날 10종목을 독립 표본으로 계산하지 않았다.', '',
    '| 연도 | 기존 모델 적중률 | 선택 모델 적중률 | 후보 전체 상승 비율 |',
    '|---|---:|---:|---:|']
    for year in sorted(yearly.year.unique()):
        g=yearly[yearly.year==year].set_index('model')
        lines.append(f'| {year} | {pct(g.loc["v1_logit","hit_rate"])} | {pct(g.loc[selected,"hit_rate"])} | {pct(g.loc[selected,"pool_hit_rate"])} |')
    lines+=['','2026년은 12월 8일 예측까지의 부분 연도. 보합은 비상승으로 처리. 후보 전체 상승 비율은 일별 후보를 동일 비중으로 뽑았을 때의 비교 기준이며 코스피 지수 수익률이 아니다.','',
    '## 실제 매수 가능 시점을 고려한 보조 평가','',
    '| 방법 | 다음 날 시가→종가, 비용 전 일평균 | 왕복 0.30% 비용 가정 후 일평균 |',
    '|---|---:|---:|']
    for row in hold.to_dict('records'):
        lines.append(f'| {NAMES[row["model"]]} | {pct(row["mean_open_close_gross"])} | {pct(row["mean_open_close_net_assumed_30bp"])} |')
    lines+=['',
    '매일 상위 10개 동일가중, 다음 날 시가 매수·종가 매도, 거래 불가 시 현금 보유 가정. 왕복 0.30%는 비용 민감도를 보기 위한 일괄 가정이며 실제 세율이나 특정 증권사 수수료를 뜻하지 않는다. 현재 종가→다음 종가 적중률과 다음 시가→종가 수익률은 서로 다른 지표다. 가격 제한·호가·시장 충격·주문 체결 실패·자금 규모를 재현하지 못하므로 실현 수익으로 해석하면 안 된다.','',
    '## 변경한 내용','',
    '- 종가 기반 변수 23개: 1/2/3/5/10/20/60일 수익률, 단·중기 변동성, 이동평균 괴리, RSI, 60일 고점 대비 하락, 이전 수익률, 날짜별 종목 순위, 표본 내 동일가중 평균/상승 비율 및 상대수익률.',
    '- 로지스틱과 얕은 비선형 모델을 비교하고, 단순 하락 종목 선택이 더 나은지도 점검. 최종 선택은 과거 비교 구간에서만 수행.',
    '- 다음 거래일이 아닌 여러 날 뒤 가격을 라벨로 연결하지 않음. 선정 종목 결과가 누락되면 중단. 확률 점수는 별도 보정하지 않았으므로 개별 종목의 확률 수치를 보장된 빈도로 해석하지 않음.',
    '- 모델 재현 코드, 선택 파일, 일별 성적, 연도별 성적, 데이터 해시와 테스트 저장.','',
    '## 해석의 한계','',
    '**현재 상장종목 기반 생존편향이 남아 있다.** 과거에 상장폐지된 종목과 과거 시장 이전을 완전히 재현하지 못한다. 따라서 당시 코스피 전체에 실제로 투자했을 때의 성과를 확정하는 검증은 아니다.',
    '',
    '원본은 공급자가 제공한 수정가격 이력이다. 기업행위의 소급 수정과 종가×거래량 필터 때문에 실제 당시의 체결대금·투자가능 목록과 다를 수 있다. 공시·뉴스·투자자 수급을 사용하지 않았고, 데이터 공급자가 과거 값을 수정할 수도 있다. 이번 입력 스냅샷과 SHA-256을 보관해 이번 계산을 재현할 수 있도록 했다.',
    '',
    f'데이터 SHA-256: `{manifest["sha256"]}`.',
    f'실행 환경: Python {selection["python"]}, pandas {selection["pandas"]}, scikit-learn {selection["sklearn"]}.',
    '',
    '## 재현','',
    '원본 데이터 압축파일의 prices.parquet, manifest.json, universe.csv를 research_data 아래에 놓은 뒤 실행한다. 재수집 시에는 제공자 변경이나 종목 목록 변경으로 입력이 달라질 수 있다. 선택 파일이 이미 존재하면 새 디렉터리에서 검증을 재현해야 한다.','',
    '```bash','pip install -r requirements.txt','python -m unittest -v','export KOSPI_RESEARCH_OUT=research_reproduction','python research.py prepare','python research.py validation','python research.py holdout','python research.py report','python make_research_report.py','```','',
    '상세 CSV·설정은 [research_results](research_results), 사전 설계는 [RESEARCH_PLAN.md](RESEARCH_PLAN.md), 원본 API는 [NAVER 일별 시세](https://fchart.stock.naver.com/sise.nhn?symbol=005930&timeframe=day&count=3500&requestType=0).']
    pool_ci=ci['selected_vs_pool_hit_difference']
    insert=lines.index('## 실제 매수 가능 시점을 고려한 보조 평가')
    pool_note=f'후보 전체 상승 비율 대비 차이의 95% 구간: **{100*pool_ci["low95"]:+.2f}~{100*pool_ci["high95"]:+.2f}%p**. 0을 포함하므로 전체 후보에서 고르는 것보다 안정적으로 낫다고 확정할 수 없다.'
    lines[insert:insert]=[pool_note,'','## 확률과 순위의 정확도','','| 방법 | 일별 후보 전체 평균 AUC ↑ | 평균 Brier 오차 ↓ |','|---|---:|---:|']+[f'| {NAMES[row["model"]]} | {row["mean_daily_auc_all"]:.5f} | {row["mean_brier_all"]:.5f} |' for row in hold.to_dict('records')]+['','선정 모델의 순위 판별력(AUC)은 높아졌지만 후보 전체의 확률 오차(Brier)는 오히려 커졌다. 모든 의미에서 모델 정확도가 개선됐다고 해석하면 안 된다.','']
    Path('BACKTEST_REPORT_20261209.md').write_text('\n'.join(lines)+'\n')
    print(verdict,flush=True)

if __name__=='__main__': main()
