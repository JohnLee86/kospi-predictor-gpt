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
