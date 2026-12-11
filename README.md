# 코스피 다음 거래일 상승 예측
장 마감 후 일봉으로 다음 거래일 종가가 기준일 종가보다 높을 확률을 추정하는 Python CLI입니다. 자동 주문 기능은 없습니다. 정확도나 수익을 보장하지 않으며 실전 성능은 아직 검증되지 않았습니다.

## 실행 (Python 3.11 이상)
```bash
pip install -r requirements.txt
python predictor.py collect --start 2023-01-01 --end 2026-12-09 --out prices.csv
python predictor.py backtest --data prices.csv --days 20
python predictor.py predict --data prices.csv --asof 2026-12-09 --top 10
```
수집 시작·종료일과 예측 기준일은 실행 시점에 맞게 변경하세요. 거래일의 확정 일봉을 사용하며 당일 예측은 한국시간 18시 이후 실행합니다. 주말·휴장일을 기준일로 지정하면 후보가 없어 중단됩니다. 모든 코스피 종목 수집에는 시간이 걸립니다. 수집 실패는 `prices.csv.errors.json`에 기록되므로 누락 종목을 확인하세요. 데이터 공급자가 지연되면 당일 후보가 일부 누락될 수 있습니다. 입력 CSV는 date,code,name,open,high,low,close,volume 열이 필요합니다.

## 결과
- `output/prediction-YYYY-MM-DD.csv`: 종목코드·이름·종가·추정 상승 확률. 기존 파일은 덮어쓰지 않습니다.
- `output/backtest-daily.csv`: 날짜별 상위 종목 적중률과 유동성 조건을 충족하는 전체 후보의 상승 비율.
- `output/backtest-picks.csv`, `output/metrics.json`: 과거 선정 종목, 적중률, Brier 점수와 AUC. AUC는 선정 종목 내 지표입니다.

1·5·20일 수익률, 변동성, 거래량 비율, 일중 범위, 갭, 이동평균 괴리율로 로지스틱 회귀를 매 예측일 다시 학습합니다. 날짜 단위로 학습과 평가를 분리하고 해당 시점까지 결과가 알려진 표본만 학습합니다. 최소 60개 학습 거래일이 필요하므로 1년 이상 가격 데이터를 권장합니다. 후보는 20일 평균 거래대금 10억원 이상이며 `--min-value`로 변경합니다. 확률은 모델 추정치로 별도 보정하지 않았습니다.

종가→종가 변화는 예측 이후 매수 가능한 수익률과 다릅니다. 수수료·세금·슬리피지는 반영하지 않습니다. 현재 상장목록으로 과거를 평가하므로 생존편향이 있으며 상장폐지 종목을 포함하는 시점별 종목목록 검증은 추가 개발이 필요합니다. 기업행위·가격수정 여부는 공급자 원자료를 확인하세요. 이 버전은 수동 실행이며 정기 실행은 설정하지 않았습니다. 매일 새 데이터로 실행하면 학습 데이터가 늘어나지만 성능이 자동 개선되는 것은 아닙니다.

## 네트워크 없이 기능 확인
```bash
python predictor.py demo --out demo.csv
python predictor.py backtest --data demo.csv --days 5
python -m unittest -v
```
데모는 무작위 합성 데이터이며 시장 성과 근거가 아닙니다.

데이터 API: https://github.com/FinanceData/FinanceDataReader

## 10년 데이터 개선 실험 (2026-12-09)

[상세 결과 보고서](BACKTEST_REPORT_20261209.md)와 [사전 평가 설계](RESEARCH_PLAN.md)를 참고하세요. 현재 코스피 935개 종목의 약 10년 시세를 수집해, 2019~2023년에 모델을 비교하고 선택을 고정한 뒤 2024년 이후를 별도로 평가했습니다. 기존 `predictor.py`는 비교용 원형으로 유지하며, 검증에서 선택한 모델은 `predict_improved.py`에서 사용할 수 있습니다. 모델 이름의 improved는 개발 버전을 구분하는 이름이며 수익 개선을 보장하지 않습니다.

데이터를 새로 받을 때는 `python collect_research.py`를 실행하세요. 원본 입력 스냅샷을 사용하는 경우 압축파일의 가격 Parquet와 메타데이터를 `research_data/` 아래에 놓습니다. 공개 저장소에는 원본 가격 전체를 포함하지 않습니다. 재수집 시 현재 종목 목록과 공급자 수정 때문에 이번 결과와 입력이 달라질 수 있습니다.

기존 결과 파일을 유지하면서 재현하려면 별도 출력 폴더를 사용합니다.

```bash
export KOSPI_RESEARCH_OUT=research_reproduction
python research.py prepare
python research.py validation
python research.py holdout
python research.py report
python make_research_report.py
```

검증에서 선택한 모델로 새 기준일의 후보를 계산하려면, 수집 데이터와 지표를 갱신한 뒤 실행합니다. 확정된 일봉이 있는 기준일만 사용하세요.

```bash
python predict_improved.py --asof 2026-12-09
```

`research_results/selection.json`은 최종 평가 전에 고정한 후보와 설정입니다. 모델 개선 여부는 최종 평가와 비용 가정을 함께 보고 판단해야 합니다. 일별 적중률의 블록 부트스트랩은 같은 날 종목 간 상관과 날짜별 의존성을 일부 고려하지만, 현재 상장종목 기반 생존편향을 없애지는 못합니다.

## 적중률 70% 목표 추가 실험 (2026-12-11)

[추가 실험 보고서](TARGET70_REPORT.md)와 [사전 설계](TARGET70_PLAN.md)를 저장했습니다. 가격·거래량·시장 상태 추가, 최근 자료 가중, 과거 실제 예측 기반 확률 보정, 앙상블 및 추천 보류 조건을 시험했습니다. **70% 목표는 달성하지 못했으며 기존 기본 모델은 교체하지 않습니다.** 새 코드는 연구용입니다.

이번 2024~2026 평가는 이전에 살펴본 자료를 재사용한 결과입니다. 새로운 미사용 검증이나 미래 실전 성과로 해석할 수 없습니다. 예측 점수 0.70을 실제 적중률 70%라고 표현하지 않으며, 추천이 없으면 적중률은 해당 없음으로 표시합니다.

이전 실험의 입력 및 월별 OOS 예측 파일을 만든 뒤 실행할 수 있습니다.

```bash
python target70.py development
python target70.py select
python target70.py retrospective
python target70.py report
python make_target70_report.py
```

선택 파일은 재평가 전 고정되며, 이미 존재하면 덮어쓰지 않습니다. 월별 예측 캐시는 재실행 시 재사용하므로 원본 자료·설정·코드를 바꿔 실험할 때는 별도의 결과 폴더를 사용해야 합니다.

## 재무·기사 통합 및 일일 운영

[10% 원인 분석과 실제 개선 범위](V3_IMPROVEMENT_REPORT.md), [운영 지침](OPS_RUNBOOK.md)을 참고하세요. `collect_context.py`, `multimodal.py`, `ops_runner.py`로 시점이 기록된 재무·국내외 기사·기업 발표를 결합합니다. 현재는 데이터 수집과 추천 통제를 개선한 단계이며, 새 뉴스 모델의 적중률 향상을 검증한 것은 아닙니다. 정기 발송은 연결된 비공개 예약 작업이 Gmail 도구로 처리하며 이 공개 저장소에는 수신 주소·비밀번호를 저장하지 않습니다.
