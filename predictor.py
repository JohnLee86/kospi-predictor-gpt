"""After-close KOSPI research pipeline. No brokerage connection."""
import argparse
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

FEATURES = ['r1', 'r5', 'r20', 'volatility', 'volume_ratio', 'range', 'gap', 'ma20']


def features(prices):
    pieces = []
    for code, g in prices.groupby('code'):
        g = g.sort_values('date').copy()
        c = g.close
        for n in (1, 5, 20):
            g[f'r{n}'] = c.pct_change(n, fill_method=None)
        g['volatility'] = g.r1.rolling(20).std()
        g['volume_ratio'] = g.volume / g.volume.rolling(20).mean()
        g['range'] = (g.high - g.low) / c
        g['gap'] = g.open / c.shift(1) - 1
        g['ma20'] = c / c.rolling(20).mean() - 1
        g['liquidity'] = (c * g.volume).rolling(20).mean()
        g['target_date'] = g.date.shift(-1)
        g['next_return'] = c.shift(-1) / c - 1
        g['target'] = np.where(g.next_return.notna(), (g.next_return > 0).astype(float), np.nan)
        pieces.append(g)
    if not pieces:
        raise ValueError('가격 데이터가 없습니다.')
    return pd.concat(pieces).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)


def training_rows(frame, day):
    # A label is usable only when its outcome is already known at the close of day.
    return frame[(frame.date < day) & (frame.target_date <= day) & frame.target.notna()]


def predict(frame, day, top=10, min_value=1e9):
    train = training_rows(frame, day)
    candidates = frame[(frame.date == day) & (frame.volume > 0) & (frame.liquidity >= min_value)].copy()
    if train.date.nunique() < 60 or train.target.nunique() != 2:
        raise ValueError('최소 60거래일의 학습 표본과 상승/비상승 표본이 필요합니다.')
    if candidates.empty:
        raise ValueError('해당 날짜의 유동성 조건을 충족하는 종목이 없습니다.')
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500, random_state=42))
    model.fit(train[FEATURES], train.target)
    candidates['probability'] = model.predict_proba(candidates[FEATURES])[:, 1]
    return candidates.sort_values(['probability', 'code'], ascending=[False, True]).head(top)


def collect(start, end, out):
    import FinanceDataReader as fdr
    listing = fdr.StockListing('KOSPI')
    rows, errors = [], []
    for _, stock in listing.iterrows():
        code = str(stock.Code).zfill(6)
        try:
            g = fdr.DataReader(code, start, end).reset_index()
            g.columns = [str(c).lower() for c in g.columns]
            g['code'], g['name'] = code, stock.Name
            rows.append(g[['date', 'code', 'name', 'open', 'high', 'low', 'close', 'volume']])
        except Exception as exc:
            errors.append({'code': code, 'error': str(exc)})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out + '.errors.json').write_text(json.dumps(errors, ensure_ascii=False, indent=2))
    if not rows:
        raise RuntimeError('수집 실패: 오류 파일을 확인하세요.')
    pd.concat(rows).to_csv(out, index=False)
    print(f'{len(rows)}/{len(listing)}종목 수집; 실패 {len(errors)}종목. 오류: {out}.errors.json')


def load(path):
    p = pd.read_csv(path, dtype={'code': str}, parse_dates=['date'])
    required = {'date', 'code', 'name', 'open', 'high', 'low', 'close', 'volume'}
    if not required.issubset(p.columns) or p.duplicated(['date', 'code']).any():
        raise ValueError('필수 열 누락 또는 종목/날짜 중복')
    cols = ['open', 'high', 'low', 'close', 'volume']
    p[cols] = p[cols].apply(pd.to_numeric, errors='raise')
    if p[cols].isna().any().any() or (p[cols[:4]] <= 0).any().any() or (p.volume < 0).any():
        raise ValueError('누락 또는 비정상 가격/거래량')
    return features(p)


def demo(out):
    rng = np.random.default_rng(42)
    rows = []
    for i in range(30):
        c = 10000.
        for d in pd.bdate_range('2024-01-02', periods=300):
            o = c * np.exp(rng.normal(0, .005))
            c = o * np.exp(rng.normal(.0002, .018))
            rows.append([d, f'{i:06}', f'DEMO {i}', o, max(o,c)*1.01, min(o,c)*.99, c, rng.integers(100000,1000000)])
    pd.DataFrame(rows, columns=['date','code','name','open','high','low','close','volume']).to_csv(out,index=False)


def main():
    parser = argparse.ArgumentParser(description='코스피 다음 거래일 종가 상승 확률 연구 도구')
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('collect'); c.add_argument('--start', required=True); c.add_argument('--end', required=True); c.add_argument('--out', default='prices.csv')
    d = sub.add_parser('demo'); d.add_argument('--out', default='demo.csv')
    for command in ('predict','backtest'):
        p = sub.add_parser(command); p.add_argument('--data', required=True); p.add_argument('--out', default='output'); p.add_argument('--top', type=int, default=10); p.add_argument('--min-value', type=float, default=1e9)
        if command == 'predict': p.add_argument('--asof', required=True)
        else: p.add_argument('--days', type=int, default=20)
    a = parser.parse_args()
    if a.command == 'collect': return collect(a.start,a.end,a.out)
    if a.command == 'demo': return demo(a.out)
    if a.top < 1: parser.error('--top must be positive')
    f = load(a.data); out = Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.command == 'predict':
        day = pd.Timestamp(a.asof)
        now = datetime.now(ZoneInfo('Asia/Seoul'))
        if day.date() > now.date() or (day.date() == now.date() and now.hour < 18):
            raise ValueError('당일 예측은 한국시간 18시 이후 확정 일봉으로 실행하세요.')
        result = predict(f,day,a.top,a.min_value)
        dest = out / f'prediction-{a.asof}.csv'
        if dest.exists(): raise FileExistsError('기존 예측 기록은 덮어쓰지 않습니다.')
        result[['date','code','name','close','probability']].to_csv(dest,index=False)
        print(result[['code','name','probability']].to_string(index=False))
    else:
        if a.days < 1: parser.error('--days must be positive')
        dates = sorted(f.loc[f.target.notna(),'date'].unique())[-a.days:]
        selections, scores = [], []
        for day in dates:
            picks = predict(f,day,a.top,a.min_value)
            # All selected stocks must have the same next market session outcome.
            next_day = f.loc[f.date > day,'date'].min()
            if picks.target.isna().any() or not (picks.target_date == next_day).all():
                raise ValueError(f'{day}: 다음 거래일 결과 누락/거래정지. 평가 전 데이터를 확인하세요.')
            selections.append(picks)
            eligible = f[(f.date == day)&(f.volume>0)&(f.liquidity>=a.min_value)&(f.target_date==next_day)]
            scores.append({'date':str(pd.Timestamp(day).date()), 'hit_rate':float(picks.target.mean()),'baseline':float(eligible.target.mean()), 'mean_close_return':float(picks.next_return.mean())})
        r = pd.concat(selections)
        summary = {'days':len(scores),'selected_count':len(r),'hit_rate':float(r.target.mean()),'baseline_daily_mean':float(np.mean([s['baseline'] for s in scores])), 'brier':float(brier_score_loss(r.target,r.probability)), 'auc':float(roc_auc_score(r.target,r.probability)) if r.target.nunique()==2 else None, 'note':'종가 대비 종가 방향 평가. 매매 수익률 아님. 현재 상장종목 기반 생존편향 존재.'}
        r.to_csv(out/'backtest-picks.csv',index=False)
        pd.DataFrame(scores).to_csv(out/'backtest-daily.csv',index=False)
        (out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
