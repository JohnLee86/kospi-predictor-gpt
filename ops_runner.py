"""Scheduled operating entrypoints. Sends nothing itself; Gmail connector delivers packet."""
import argparse,html,json,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from multimodal import join_context,recommendation_policy,fit_hybrid,can_promote

KST=ZoneInfo('Asia/Seoul')


def calendar(date):
    import exchange_calendars as xc
    cal=xc.get_calendar('XKRX')
    day=pd.Timestamp(date)
    if not cal.is_session(day):return None
    return str(cal.previous_session(day).date())


def run(args):subprocess.run([sys.executable]+args,check=True)


def packet(root,subject,body,attachments=None):
    value={'subject':subject,'html':body,'attachments':attachments or [],'destination':'authenticated Gmail owner, resolved privately by scheduled agent','delivery_status':'prepared_not_sent'}
    (root/'email_packet.json').write_text(json.dumps(value,ensure_ascii=False,indent=2))
    print(json.dumps({'packet':str(root/'email_packet.json'),'status':'prepared_not_sent'},ensure_ascii=False))


def morning(date):
    asof=calendar(date)
    root=Path('daily_forecasts')/date;root.mkdir(parents=True,exist_ok=True)
    if not asof:
        (root/'holiday.json').write_text(json.dumps({'date':date,'status':'market_closed'}));print('Market closed; no forecast');return
    if (root/'email_packet.json').exists():print('Existing packet preserved; check delivery receipt before any send');return
    if not (root/'forecast.csv').exists():run(['daily_forecast.py','--asof',asof,'--target',date,'--top','300'])
    if not (root/'ensemble_forecast.csv').exists():run(['daily_ensemble.py','--asof',asof,'--target',date,'--top','300'])
    run(['collect_context.py','--universe',str(root/'ensemble_forecast.csv')])
    context=Path(Path('context_data/latest_run.txt').read_text().strip())
    events=json.loads((context/'events.json').read_text());financial=json.loads((context/'financial_snapshots.json').read_text());manifest=json.loads((context/'manifest.json').read_text())
    frame=pd.read_csv(root/'ensemble_forecast.csv',dtype={'code':str})
    frame['prediction_cutoff']=datetime.now(timezone.utc).isoformat()
    frame=join_context(frame,events,financial)
    frame['probability']=frame.ensemble_probability
    frame['prediction_mode']='price_ensemble_with_text_risk_monitor; learned_multimodal_not_yet_validated'
    registry=Path('model_registry/active.json')
    status=json.loads(registry.read_text()) if registry.exists() else {'mode':'price_only','out_of_time_validated':False}
    # Only an explicitly promoted and hash-verified hybrid artifact can change probabilities.
    if status.get('mode')=='hybrid' and status.get('out_of_time_validated'):
        import hashlib,joblib
        model_path=Path(status['artifact'])
        if hashlib.sha256(model_path.read_bytes()).hexdigest()!=status['sha256']:raise ValueError('Model artifact hash mismatch')
        frame['probability']=joblib.load(model_path).predict_proba(frame)[:,1]
        frame['prediction_mode']='validated_hybrid'
    frame['out_of_time_validated']=bool(status.get('out_of_time_validated',False))
    frame['point_in_time_data_verified']=not manifest['errors']
    # Return-model validation is separate; absent evidence is never silently assumed positive.
    frame['expected_net_return']=np.nan
    frame['global_risk_alert']=frame.news_negative_flags>=3
    frame=recommendation_policy(frame).sort_values(['probability','code'],ascending=[False,True]).reset_index(drop=True)
    frame.to_json(root/'features_before_outcomes.json',orient='records',force_ascii=False,date_format='iso')
    top=frame.head(100).copy()
    if len(top)<100:raise ValueError(f'Only {len(top)} candidates; report shortage, never invent stocks')
    # Baseline evaluation continues using immutable prior closes and all 100 ranked names.
    top['rank']=np.arange(1,len(top)+1)
    top.to_csv(root/'selected100.csv',index=False)
    qualified=int(top.recommendation_eligible.sum())
    view=top[['rank','name','code','close','probability','news_count','financial_available','recommendation_eligible']].copy()
    body=f'<h2>{html.escape(date)} 코스피 상대순위 100종목</h2><p>전일 마감 기준: {asof}. 상승 강신호 통과 {qualified}개. 약한 신호는 관찰 후보이며 억지로 매수 추천하지 않습니다.</p><p>실제 모드: {html.escape(str(top.prediction_mode.iloc[0]))}. 기사·기업발표·재무 스냅샷을 기록했고, 학습된 멀티모달 모델은 검증 전까지 성능을 주장하지 않습니다. 수집 오류 {len(manifest["errors"])}건.</p>'+view.to_html(index=False,escape=True)
    from html import escape
    for note in sorted(Path("nightly_experiments").glob("*/morning_"+date+".txt")):
        body+="<p>"+escape(note.read_text().strip())+"</p>"
    packet(root,f'[코스피] {date} 상위 100종목 — 강신호 {qualified}개',body,[str(root/'selected100.csv')])


def close(date):
    if not calendar(date):print('Market closed');return
    root=Path('daily_forecasts')/date
    if not (root/'selected100.csv').exists():raise ValueError('No frozen morning list. Do not reconstruct winners after outcomes.')
    # The published morning file is separate from exploratory preselection.
    import shutil,hashlib
    evalroot=root/'selected100_evaluation';evalroot.mkdir(exist_ok=True)
    if (evalroot/'results.csv').exists():print('Existing close evaluation preserved');return
    # Evaluate exactly the frozen 100 via the same retrieval and verified arithmetic module.
    from evaluate_daily import fetch,direction
    import concurrent.futures as cf
    selected=pd.read_csv(root/'selected100.csv',dtype={'code':str})
    raw=evalroot/'raw';raw.mkdir(exist_ok=True)
    quotes={}
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        jobs=[pool.submit(fetch,c,date,raw) for c in selected.code]
        for job in cf.as_completed(jobs):
            code,bar,_,_=job.result();quotes[code]=bar
    rows=[]
    for r in selected.to_dict('records'):
        b=quotes[r['code']];base=float(r['close'])
        rows.append({'code':r['code'],'name':r['name'],'base_close':base,'today_close':b['close'],'today_high':b['high'],'close_change_pct':100*(b['close']/base-1),'high_change_pct':100*(b['high']/base-1),'target':int(b['close']>base),'open_close_net':((b['close']/b['open']-1)-.003) if b['open']>0 and b['volume']>0 else 0.0})
    results=pd.DataFrame(rows);results.to_csv(evalroot/'results.csv',index=False)
    features=pd.read_json(root/'features_before_outcomes.json',dtype={'code':str})
    features=features.merge(results[['code','target','open_close_net']],on='code',validate='one_to_one')
    features['label_available_at']=datetime.now(timezone.utc).isoformat()
    features['regular_session_verified']=False
    history=Path('ops_history');history.mkdir(exist_ok=True)
    features.to_json(history/f'{date}.json',orient='records',force_ascii=False,date_format='iso')
    summary={'date':date,'evaluated':len(results),'close_hit_rate':float(results.target.mean()),'intraday_high_above_rate':float((results.high_change_pct>0).mean()),'mean_close_change_pct':float(results.close_change_pct.mean()),'source_session_status':'provider daily bars; regular-session-only settlement not independently verified','promotion_blocked_until_session_verified':True}
    (evalroot/'summary.json').write_text(json.dumps(summary,indent=2))
    body=f'<h2>{date} 100종목 평가</h2><p>종가 상승 비율 {summary["close_hit_rate"]:.1%}, 장중 전일 종가 상회율 {summary["intraday_high_above_rate"]:.1%}. 두 지표를 구분합니다.</p><p>정규장만의 확정 가격 여부는 별도 검증 전이므로 제공자 일봉 기준 잠정 평가로 표시합니다.</p>'+results.to_html(index=False,escape=True)
    packet(evalroot,f'[코스피 평가] {date} 적중률 {summary["close_hit_rate"]:.1%}',body,[str(evalroot/'results.csv')])


def night(date):
    out=Path('nightly_experiments')/datetime.now(KST).strftime('%Y-%m-%d_%H%M%S');out.mkdir(parents=True,exist_ok=True)
    files=sorted(Path('ops_history').glob('*.json')) if Path('ops_history').exists() else []
    if not files:
        result={'status':'collecting_point_in_time_history','changes':'news/financial collectors, risk gating and data audit enabled; no unsupported accuracy claim','auto_promoted':False}
    else:
        data=pd.concat([pd.read_json(p,dtype={'code':str}) for p in files],ignore_index=True)
        days=sorted(pd.to_datetime(data.prediction_cutoff,utc=True).dt.date.unique())
        result={'status':'insufficient_forward_history','days':len(days),'required_for_train_and_final':120,'auto_promoted':False}
        if len(days)>=120:
            boundary=days[-60];dates=pd.to_datetime(data.prediction_cutoff,utc=True).dt.date
            train=data[dates<boundary];test=data[dates>=boundary]
            if pd.to_datetime(train.label_available_at,utc=True).max()>=pd.to_datetime(test.prediction_cutoff,utc=True).min():raise ValueError('Training outcomes overlap final prediction period')
            numeric=[c for c in ['r1','r5','r20','liquidity','previous_probability','new_probability','news_count','news_negative_flags','news_positive_flags','company_release_count','foreign_news_count','financial_available','financial_age_days','fin_per','fin_pbr','fin_eps','fin_bps','fin_dividendYieldRatio','fin_marketValue'] if c in train]
            model=fit_hybrid(train,numeric)
            p=model.predict_proba(test)[:,1]
            # Accuracy alone cannot qualify deployment; explicit ablation/net-return evidence required.
            result={'status':'hybrid_candidate_fitted_shadow_only','train_rows':len(train),'test_rows':len(test),'classification_accuracy':float(((p>=.5)==test.target).mean()),'auto_promoted':False,'reason':'separate news ablation, paired day-block interval, verified regular-session prices and positive net-return evidence still required'}
            import joblib
            joblib.dump(model,out/'candidate.joblib')
    (out/'experiment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['morning','close','night']);p.add_argument('--date',default=datetime.now(KST).date().isoformat());a=p.parse_args()
    {'morning':morning,'close':close,'night':night}[a.mode](a.date)

if __name__=='__main__':main()
