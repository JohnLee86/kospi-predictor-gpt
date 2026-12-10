"""Report all predeclared comparisons without hiding non-recommendation days."""
import json
from pathlib import Path
import pandas as pd
R=Path('target70_results')
NAMES={'new_daily10':'추가 변수·보정 모델 / 매일 10개','blend_daily10':'이전 모델과 앙상블 / 매일 10개','selected_policy':'과거 구간에서 고정한 정책','literal_probability70':'보정 점수 0.70 이상만 추천'}

def percent(x):return '해당 없음' if x is None else f'{x*100:.2f}%'

def main():
    result=json.loads((R/'report.json').read_text())
    frozen=json.loads((R/'frozen_policy.json').read_text())
    old=pd.read_csv('research_results/holdout-summary.csv').set_index('model').loc['close_boost']
    achieved=any(x['meets_70_evidence'] for x in result['policies'].values())
    title='과거 재평가에서 70% 조건을 충족했으나 미래 검증은 아직 필요하다.' if achieved else '사전에 정한 검증 조건에서 적중률 70% 목표를 달성하지 못했다.'
    lines=['# 코스피 다음 거래일 상승 예측: 적중률 70% 목표 추가 실험','',f'**{title}**','',
    '실험 기준일: 2026-12-11. 원자료 종료일: 2026-12-09. 타깃은 계속 **다음 거래일 종가 > 기준일 종가**이며, 보합은 비상승이다. 수익률이나 예측 기간을 바꿔 70%를 만든 실험이 아니다.','',
    '## 결과 해석','',
    '**2024~2026은 이전 실험에서 이미 살펴본 자료다.** 이번 실험에서는 매 시점 미래 라벨을 학습에 쓰지 않았지만, 평가 자료 자체는 재사용했다. 아래 수치를 새 미사용 검증 또는 실전 미래 성과라고 표현할 수 없다.','',
    f'비교 기준인 이전 종가 모델의 매일 10개 적중률은 {percent(float(old.hit_rate))}였다. 기존 결과와 같은 약 715거래일을 비교한다.','',
    '| 방식 | 상승 적중률 | 추천 종목·일 | 추천 날짜 | 전체 날짜 대비 추천 비중 | 날짜 블록 95% 구간 |',
    '|---|---:|---:|---:|---:|---:|']
    for key,r in result['policies'].items():
        bounds='해당 없음' if r['block95'][0] is None else f'{percent(r["block95"][0])}~{percent(r["block95"][1])}'
        lines.append(f'| {NAMES[key]} | {percent(r["precision"])} | {r["picks"]:,} | {r["active_days"]}/{r["total_days"]} | {percent(r["coverage"])} | {bounds} |')
    lines+=['',
    '종목·일은 같은 종목을 다른 날 추천하면 별도 1건으로 센다. 95% 구간은 모든 날짜(추천 없는 날 포함)를 20거래일씩 블록으로 재표집한 3,000회 계산이다. 보정 점수가 0.70이라는 이유만으로 실제 적중률이 70%라고 해석하지 않는다. 추천이 0건이면 적중률은 해당 없음이다.','',
    '70% 증거 기준: 평가 적중률 70% 이상 + 200종목·일 이상 + 60추천일 이상 + 날짜 블록 95% 하한 70% 이상. 이 표본 수는 최소 조건이며 향후 충분한 실전 검증을 대체하지 않는다.','',
    '## 바꾼 점','',
    '- 거래대금 조건을 만족하는 표본에 집중해 학습하고, 최근 표본에 더 큰 비중을 부여했다. 직전 504거래일, 가중치 반감기 126거래일, 매월 재학습.',
    '- 종가 추세·변동성·상대 순위에 거래량·당일 가격 몸통/꼬리·시장 내 분산·상승 비율·요일 등을 추가했다. 현재 장 마감까지의 정보만 사용했다.',
    '- 새로운 종목 모델과, 표본 내 다음날 상승종목 비중이 절반을 넘는지 예측하는 보조 시장 모델을 구축했다. 보조 시장 점수는 개별 종목 상승 확률이 아니다.',
    '- 직전 6개월의 과거 실제 예측과 이미 관측된 결과로 sigmoid 확률 보정을 수행했다. 표본 5천 건/40일 미만이면 원래 점수를 사용했다. 훈련 내 예측이나 미래 결과로 보정하지 않았다.',
    '- 이전 종가 모델과 새 모델을 섞는 앙상블, 추천 개수·확률 하한·시장 조건에 따라 추천을 보류하는 정책을 비교했다.','',
    '## 정책 선택 기록','',
    '- 2019~2021: 사전 고정한 72개 정책을 비교하고, 최소 200종목·일 및 60일 조건을 충족하는 정책 중 Wilson 하한 기준 5개만 선정.',
    '- 2022~2023: 위 후보를 비교해 정책 1개를 고정한 후, 이전에 사용한 2024~2026을 재평가. 과거 정책 탐색의 선택 편향이 남으므로 재평가 결과만으로 미래 70%를 입증하지 않는다.',
    f'- 고정 정책: 점수 `{frozen["policy"]["score"]}`, 하루 최대 `{frozen["policy"]["top"]}`종목, 확률 하한 `{frozen["policy"]["minimum_probability"]}`, 시장 점수 하한 `{frozen["policy"]["market_minimum"]}`.',
    f'- 선택 구간(2022~2023)의 실제 적중률: {percent(frozen["validation"]["precision"])}, 추천 {frozen["validation"]["picks"]:,}건/{frozen["validation"]["active_days"]}일.',
    '- 모든 탐색 정책과 실패·무추천 결과도 저장했다. 평가 결과를 보고 추천 기준을 다시 고르지 않았다.','',
    '## 수익률도 확인','',
    '| 방식 | 추천한 날 시가→종가 비용 전 평균 | 추천한 날 비용 후 평균 | 추천 없는 날 현금 포함 비용 후 평균 |',
    '|---|---:|---:|---:|']
    for key,r in result['policies'].items():
        lines.append(f'| {NAMES[key]} | {percent(r["mean_daily_gross_active"])} | {percent(r["mean_daily_net_active"])} | {percent(r["mean_daily_net_all"])} |')
    lines+=['',
    '추천 다음 거래일 시가에 동일가중 매수, 종가 매도. 왕복 총비용 0.30% 일괄 가정이며 실제 세율·증권사 수수료를 뜻하지 않는다. 거래 불가 시 현금. 호가·가격 제한·체결 실패·시장 충격은 재현하지 못했다. 종가→다음 종가 상승을 맞힌 비율과 실제 매수 가능한 시가→종가 수익률은 다르다.','',
    '## 한계와 운영 판단','',
    '현재 상장목록 기반 생존편향, 과거 수정가격 소급 반영, 실제 체결 차이가 남는다. 이전 결과를 본 뒤 같은 기간으로 개발했으므로 엄격한 새 독립 평가도 아니다. 이번 결과만으로 실전 추천 시스템의 70% 성능을 약속하거나 자동 매매를 활성화하지 않는다.',
    '',
    '70%를 확인하려면 정책을 고정한 이후의 미래 예측을 결과가 나오기 전에 기록하고, 추천 횟수·관망일·적중률·비용 후 수익을 함께 누적해야 한다. 이 실험은 미래 데이터 수집이나 자동 실행을 설정한 것은 아니다.','',
    '## 재현','',
    '이전 입력 스냅샷, research_results/features.parquet 및 이전 월별 OOS 확률 파일이 필요하다. 이전 실험 재현으로 해당 파일을 만든 다음 아래 순서로 실행한다. 이미 완료된 결과를 덮어쓰지 않도록 frozen_policy.json은 불변으로 취급한다.','',
    '```bash','python -m unittest -v','python target70.py development','python target70.py select','python target70.py retrospective','python target70.py report','python make_target70_report.py','```','',
    '[사전 설계](TARGET70_PLAN.md) · [전체 정책 탐색과 결과](target70_results) · [확률 보정 공식 문서](https://scikit-learn.org/stable/modules/calibration.html)']
    differences=json.loads((R/'paired_differences.json').read_text()) if (R/'paired_differences.json').exists() else {}
    insert=lines.index('## 바꾼 점')
    extra=['앙상블은 고정 비교 항목이며, 이 재평가의 성적을 보고 운영 정책으로 재선택하지 않았다.','']
    if differences:
        extra+=['| 기존 종가 모델 대비 | 적중률 차이 | 차이의 날짜 블록 95% 구간 |','|---|---:|---:|']
        for key,r in differences.items():
            extra.append(f'| {NAMES[key]} | {100*r["mean"]:+.2f}%p | {100*r["low95"]:+.2f}~{100*r["high95"]:+.2f}%p |')
        extra+=['','두 비교 모두 구간에 0이 포함되어 개선이 확실하다고 판단할 수 없다.','']
    lines[insert:insert]=extra
    Path('TARGET70_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(title)

if __name__=='__main__':main()
