"""Predeclared target-70 experiment; reused historical evaluation is not untouched."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from research import CLOSE_FEATURES

ROOT=Path('target70_results'); ROOT.mkdir(exist_ok=True)
BASE=Path('research_results')
FEATURES=list(dict.fromkeys(CLOSE_FEATURES+['volume_ratio','range','gap','body','upper_wick','lower_wick','log_volume','volume_rank','range_rank','dispersion','market_vol20','breadth_change','weekday','market_lag1','market_lag2','breadth_lag1','breadth_lag2']))
DAY_FEATURES=['market1','market5','breadth','dispersion','market_vol20','breadth_change','weekday','market_lag1','market_lag2','breadth_lag1','breadth_lag2']
CONFIG={'train_sessions':504,'half_life_sessions':126,'stock_iterations':100,'stock_leaves':15,'stock_min_leaf':200,'stock_l2':20,'calibration_months':6,'calibration_min_samples':5000,'calibration_min_days':40,'seed':42,'minimum_picks':200,'minimum_active_days':60,'target':0.7,'data_end':'2026-12-09','evaluation_status':'reused retrospective evaluation, NOT untouched or prospective','cost_assumption':0.003}

def extra_features(f):
    f=f.copy().sort_values(['date','code'])
    span=(f.high-f.low).replace(0,np.nan)
    f['body']=((f.close-f.open)/span).fillna(0).clip(-1,1)
    f['upper_wick']=((f.high-f[['open','close']].max(axis=1))/span).fillna(0).clip(0,1)
    f['lower_wick']=((f[['open','close']].min(axis=1)-f.low)/span).fillna(0).clip(0,1)
    f['log_volume']=np.log1p(f.volume)
    f['volume_rank']=f.groupby('date').volume.rank(pct=True)
    f['range_rank']=f.groupby('date')['range'].rank(pct=True)
    f['dispersion']=f.groupby('date').r1.transform('std')
    day=f.groupby('date').agg(market1=('market1','first'),breadth=('breadth','first'))
    day['market_vol20']=day.market1.rolling(20,min_periods=10).std()
    day['breadth_change']=day.breadth.diff()
    for lag in (1,2):
        day[f'market_lag{lag}']=day.market1.shift(lag)
        day[f'breadth_lag{lag}']=day.breadth.shift(lag)
    for c in day.columns.difference(['market1','breadth']): f[c]=f.date.map(day[c])
    f['weekday']=f.date.dt.weekday
    return f.replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES)


def logit(p):
    p=np.clip(np.asarray(p,dtype=float),1e-5,1-1e-5)
    return np.log(p/(1-p)).reshape(-1,1)


def calibrate(past, raw, cutoff):
    usable=past[(past.target_date<cutoff)&(past.date>=cutoff-pd.DateOffset(months=6))&past.target.notna()]
    if len(usable)<5000 or usable.date.nunique()<40 or usable.target.nunique()<2:
        return np.asarray(raw),len(usable),None
    m=LogisticRegression(C=1,max_iter=200,random_state=42)
    m.fit(logit(usable.raw),usable.target)
    return m.predict_proba(logit(raw))[:,1],len(usable),str(usable.target_date.max())


def previous_predictions(stage,month):
    phase='validation' if stage=='development' else 'holdout'
    return pd.read_parquet(BASE/f'{phase}-{month}-close_boost.parquet')[['date','code','probability']].rename(columns={'probability':'previous'})


def fit(stage):
    f=extra_features(pd.read_parquet(BASE/'features.parquet'))
    start,end=('2019-01-01','2023-12-31') if stage=='development' else ('2024-01-01','2026-12-08')
    if stage=='retrospective' and not (ROOT/'frozen_policy.json').exists(): raise ValueError('Freeze policy before retrospective evaluation')
    candidate=f[f.eligible].copy()
    day=candidate.groupby('date').agg(**{c:(c,'first') for c in DAY_FEATURES},target_mean=('target','mean'),target_date=('target_date','first'))
    day['day_target']=(day.target_mean>.5).astype(int)
    days=np.array(sorted(f.date.unique()))
    months=sorted(candidate.loc[candidate.date.between(start,end),'date'].dt.to_period('M').unique())
    prior_files=sorted(ROOT.glob('development-*.parquet')) if stage=='retrospective' else []
    prior=[pd.read_parquet(p)[['date','target_date','raw','target']] for p in prior_files]
    audits=[]
    for i,month in enumerate(months):
        dest=ROOT/f'{stage}-{month}.parquet'
        if dest.exists():
            out=pd.read_parquet(dest);prior.append(out[['date','target_date','raw','target']]);continue
        cutoff=month.start_time; train_days=days[days<cutoff][-CONFIG['train_sessions']:]
        train=candidate[(candidate.date>=train_days[0])&(candidate.date<cutoff)&(candidate.target_date<cutoff)&candidate.target.notna()]
        test=candidate[(candidate.date.dt.to_period('M')==month)&candidate.date.between(start,end)].copy()
        if test.empty:continue
        assert train.target_date.max()<test.date.min()
        rank={pd.Timestamp(d):j for j,d in enumerate(train_days)}
        age=(len(train_days)-1)-train.date.map(rank).to_numpy()
        weight=np.exp2(-age/CONFIG['half_life_sessions'])
        m=HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=200,l2_regularization=20,early_stopping=False,random_state=42)
        daytrain=day[(day.index>=train_days[0])&(day.index<cutoff)&(day.target_date<cutoff)].dropna(subset=DAY_FEATURES+['target_mean'])
        dm=HistGradientBoostingClassifier(max_iter=60,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=15,early_stopping=False,random_state=42)
        with threadpool_limits(limits=3):
            m.fit(train[FEATURES],train.target,sample_weight=weight)
            raw=m.predict_proba(test[FEATURES])[:,1]
            dm.fit(daytrain[DAY_FEATURES],daytrain.day_target)
            daytest=day.loc[sorted(test.date.unique())]
            dayprob=pd.Series(dm.predict_proba(daytest[DAY_FEATURES])[:,1],index=daytest.index)
            history=pd.concat(prior,ignore_index=True) if prior else pd.DataFrame(columns=['date','target_date','raw','target'])
            calibrated,ncal,last_cal=calibrate(history,raw,cutoff)
        out=test[['date','code','name','close','target','target_date','next_return','next_open','next_volume']].copy()
        out['raw']=raw;out['calibrated']=calibrated;out['market_probability']=out.date.map(dayprob)
        old=previous_predictions(stage,month)
        out=out.merge(old,on=['date','code'],how='left',validate='one_to_one')
        if out.previous.isna().any():raise ValueError('Missing previous OOS probabilities')
        out['blend']=(out.calibrated+out.previous)/2
        out.to_parquet(dest,index=False)
        prior.append(out[['date','target_date','raw','target']])
        audits.append({'month':str(month),'train_last_label':str(train.target_date.max()),'first_test':str(test.date.min()),'calibration_last_label':last_cal,'calibration_rows':ncal,'train_rows':len(train),'test_rows':len(test)})
        pd.DataFrame(audits).to_csv(ROOT/f'{stage}-audit.csv',index=False)
        print(f'{stage} {i+1}/{len(months)} {month} train={len(train)} calibration={ncal}',flush=True)


def predictions(stage):
    files=sorted(ROOT.glob(f'{stage}-*.parquet'))
    if not files:raise ValueError('No predictions')
    return pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)


def wilson(success,n,z=1.96):
    if not n:return None,None
    p=success/n;den=1+z*z/n
    centre=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(centre-half),float(centre+half)


def select_rows(p,policy):
    x=p[(p[policy['score']]>=policy['minimum_probability'])&(p.market_probability>=policy['market_minimum'])].copy()
    return x.sort_values(['date',policy['score'],'code'],ascending=[True,False,True]).groupby('date',sort=False).head(policy['top'])


def measure(p,policy):
    x=select_rows(p,policy)
    if x.target.isna().any():raise ValueError('Selected outcome missing')
    n=len(x);days=x.date.nunique();total=p.date.nunique();success=int(x.target.sum())
    lo,hi=wilson(success,n)
    gross=np.where((x.next_open>0)&(x.next_volume>0),x.close*(1+x.next_return)/x.next_open-1,0)
    net=gross-np.where((x.next_open>0)&(x.next_volume>0),.003,0)
    x['gross']=gross;x['net']=net
    daily=x.groupby('date').agg(n=('target','size'),correct=('target','sum'),hit=('target','mean'),gross=('gross','mean'),net=('net','mean'))
    all_days=pd.Index(sorted(p.date.unique()),name='date')
    all_daily=daily.reindex(all_days).fillna(0)
    return {'policy':policy,'picks':n,'correct':success,'active_days':days,'total_days':total,'coverage':days/total,'precision':success/n if n else None,'wilson_low':lo,'wilson_high':hi,'mean_daily_net_active':float(daily.net.mean()) if n else None,'mean_daily_net_all':float(all_daily.net.mean()),'mean_daily_gross_active':float(daily.gross.mean()) if n else None},all_daily,x


def grid():
    for score,top,minimum,market in itertools.product(['calibrated','blend'],[1,3,10],[0,.5,.6,.7],[0,.6,.7]):
        yield {'score':score,'top':top,'minimum_probability':minimum,'market_minimum':market}


def select():
    if (ROOT/'frozen_policy.json').exists(): raise FileExistsError('Frozen policy is immutable')
    p=predictions('development')
    discovery=p[p.date<'2022-01-01'];validation=p[p.date>='2022-01-01']
    rows=[measure(discovery,policy)[0] for policy in grid()]
    # Publish all searched policies, including zero-recommendation failures.
    (ROOT/'discovery_grid.json').write_text(json.dumps(rows,indent=2))
    eligible=[r for r in rows if r['picks']>=200 and r['active_days']>=60]
    eligible.sort(key=lambda r:(r['wilson_low'],r['precision'],r['picks']),reverse=True)
    finalists=eligible[:5]
    checked=[measure(validation,r['policy'])[0] for r in finalists]
    (ROOT/'validation_finalists.json').write_text(json.dumps(checked,indent=2))
    viable=[r for r in checked if r['picks']>=200 and r['active_days']>=60]
    if not viable: raise ValueError('No policy with sufficient validation recommendations; no 70% claim possible')
    viable.sort(key=lambda r:(r['precision']>=.7,r['wilson_low'],r['precision']),reverse=True)
    frozen={'config':CONFIG,'policy':viable[0]['policy'],'validation':viable[0],'development_candidates':len(rows),'finalists':len(checked),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'feature_sha256':hashlib.sha256((BASE/'features.parquet').read_bytes()).hexdigest(),'status':'policy chosen using 2019-2023 only; next stage reuses previously examined 2024-2026'}
    (ROOT/'frozen_policy.json').write_text(json.dumps(frozen,indent=2))
    print(json.dumps(frozen,indent=2),flush=True)


def block_precision(daily):
    # Circular blocks preserve all days, including zero-recommendation dates.
    n=len(daily);rng=np.random.default_rng(42)
    starts=rng.integers(0,n,size=(3000,int(np.ceil(n/20))))
    idx=((starts[:,:,None]+np.arange(20))%n).reshape(3000,-1)[:,:n]
    den=daily.n.to_numpy()[idx].sum(axis=1)
    num=daily.correct.to_numpy()[idx].sum(axis=1)
    vals=num[den>0]/den[den>0]
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))] if len(vals) else [None,None]


def report():
    p=predictions('retrospective')
    frozen=json.loads((ROOT/'frozen_policy.json').read_text())
    policies={'new_daily10':{'score':'calibrated','top':10,'minimum_probability':0,'market_minimum':0},'blend_daily10':{'score':'blend','top':10,'minimum_probability':0,'market_minimum':0},'selected_policy':frozen['policy'],'literal_probability70':{'score':'calibrated','top':10,'minimum_probability':.7,'market_minimum':0}}
    results={}
    for name,policy in policies.items():
        r,d,x=measure(p,policy);r['block95']=block_precision(d)
        r['meets_70_evidence']=(r['picks']>=200 and r['active_days']>=60 and r['precision'] is not None and r['precision']>=.7 and r['block95'][0] is not None and r['block95'][0]>=.7)
        results[name]=r
        d.to_csv(ROOT/f'{name}-daily.csv',float_format='%.8f')
        x.to_parquet(ROOT/f'{name}-picks.parquet',index=False)
    output={'evaluation_status':CONFIG['evaluation_status'],'policies':results}
    (ROOT/'report.json').write_text(json.dumps(output,indent=2))
    rows=[]
    for key,r in results.items():rows.append({'method':key,**{k:v for k,v in r.items() if k not in ['policy','block95']},'block95_low':r['block95'][0],'block95_high':r['block95'][1]})
    pd.DataFrame(rows).to_csv(ROOT/'summary.csv',index=False)
    print(json.dumps(output,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','select','retrospective','report']);a=p.parse_args()
    if a.stage in ('development','retrospective'): fit(a.stage)
    elif a.stage=='select':select()
    else:report()

if __name__=='__main__':main()
