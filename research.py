"""Chronological model selection and untouched 2024+ holdout; no random CV."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits
from predictor import features, FEATURES

ROOT=Path(os.environ.get('KOSPI_RESEARCH_OUT','research_results')); ROOT.mkdir(parents=True,exist_ok=True)
CLOSE_FEATURES=['r1','r2','r3','r5','r10','r20','r60','volatility','vol5','ma20','ma60','rsi14','drawdown60','lag1','lag2','rank1','rank5','rank20','market1','market5','breadth','relative1','relative5']
V1_FEATURES=['v1_'+col for col in FEATURES]
MODELS=['v1_logit','close_logit','close_boost','reversal']
CONFIG={'validation_start':'2019-01-01','validation_end':'2023-12-31','holdout_start':'2024-01-01','end':'2026-12-09','train_sessions':756,'refit':'monthly','top':10,'min_trailing_value':1e9,'cost_assumption':0.003,'bootstrap_block_sessions':20,'bootstrap_repetitions':3000,'seed':42,'selection_rule':'maximum mean daily top10 hit rate on 2019-2023; no holdout selection'}


def prepare(prices=None, save=True, end="2026-12-09"):
    p=pd.read_parquet('research_data/prices.parquet') if prices is None else prices.copy()
    p['date']=pd.to_datetime(p.date)
    p=p[(p.date>='2016-10-01')&(p.date<=end)].sort_values(['code','date'])
    if p.duplicated(['code','date']).any(): raise ValueError('duplicate code/date')
    invalid=(p.close<=0)|p[['close','volume','open','high','low']].isna().any(axis=1)|(p.volume<0)
    audit={'input_rows':len(p),'invalid_rows':int(invalid.sum()),'stocks':p.code.nunique()}
    p=p[~invalid].copy()
    days=sorted(p.date.unique())
    next_map=dict(zip(days[:-1],days[1:]))
    f=features(p)
    f['expected_next_date']=f.date.map(next_map)
    # Never bridge a suspension/data gap and call it a one-session return.
    bad_next=f.target_date!=f.expected_next_date
    audit['nonconsecutive_or_unknown_labels']=int(bad_next.sum())
    f.loc[bad_next,['target','next_return']]=np.nan
    extra=[]
    for _,g in p.groupby('code',sort=False):
        g=g.sort_values('date').copy(); c=g.close
        g['r1']=c.pct_change(fill_method=None)
        # Features use only contemporaneous/past closes.
        for n in (2,3,10,60): g[f'r{n}']=c.pct_change(n,fill_method=None)
        g['vol5']=g.r1.rolling(5).std()
        g['ma60']=c/c.rolling(60).mean()-1
        gain=c.diff().clip(lower=0).rolling(14).mean()
        loss=-c.diff().clip(upper=0).rolling(14).mean()
        g['rsi14']=(gain/(gain+loss)).fillna(.5)
        g['drawdown60']=c/c.rolling(60).max()-1
        g['lag1']=g.r1.shift(1);g['lag2']=g.r1.shift(2)
        g['next_open']=g.open.shift(-1);g['next_volume']=g.volume.shift(-1)
        extra.append(g)
    added=['r2','r3','r10','r60','vol5','ma60','rsi14','drawdown60','lag1','lag2','next_open','next_volume']
    extra=pd.concat(extra,ignore_index=True)
    f=f.merge(extra[['code','date']+added],on=['code','date'],how='left',validate='one_to_one')
    for col in FEATURES: f['v1_'+col]=f[col]
    # Fixed, outcome-independent outlier cap for new models; keep V1 and outcomes unchanged.
    retcols=['r1','r2','r3','r5','r10','r20','r60','lag1','lag2','ma20','ma60','drawdown60']
    f[retcols]=f[retcols].clip(-1,1)
    grouped=f.groupby('date')
    for n in (1,5,20): f[f'rank{n}']=grouped[f'r{n}'].rank(pct=True)-.5
    f['market1']=grouped.r1.transform('mean')
    f['market5']=grouped.r5.transform('mean')
    f['breadth']=f.r1.gt(0).groupby(f.date).transform('mean')
    f['relative1']=f.r1-f.market1; f['relative5']=f.r5-f.market5
    f=f.replace([np.inf,-np.inf],np.nan).dropna(subset=CLOSE_FEATURES+FEATURES)
    f=f[f.date>='2016-12-09'].reset_index(drop=True)
    # A shared candidate universe across all compared methods, decided at prediction time.
    f['eligible']=(f.volume>0)&(f.liquidity>=CONFIG['min_trailing_value'])
    audit.update({'usable_rows':len(f),'usable_start':str(f.date.min()),'usable_end':str(f.date.max()),'sessions':f.date.nunique(),'candidate_rows':int(f.eligible.sum()),'large_forward_moves_abs_gt_35pct':int((f.next_return.abs()>.35).sum())})
    if save:
        (ROOT/'data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
        f.to_parquet(ROOT/'features.parquet',index=False)
        print(json.dumps(audit,ensure_ascii=False),flush=True)
    return f


def build_model(name):
    if name in ('v1_logit','close_logit'):
        return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300,random_state=42))
    return HistGradientBoostingClassifier(max_iter=70,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=300,l2_regularization=20,early_stopping=False,random_state=42)


def evaluate(f,stage,models):
    start,end=('2019-01-01','2023-12-31') if stage=='validation' else ('2024-01-01','2026-12-08')
    # Last forecast requires a known next session. No selection by future return/volume.
    candidate=f[f.eligible&(f.date>=start)&(f.date<=end)].copy()
    months=sorted(candidate.date.dt.to_period('M').unique())
    days=np.array(sorted(f.date.unique()))
    all_daily=[]; all_picks=[]; fold_audit=[]
    for i,month in enumerate(months):
        month_start=month.start_time
        train_days=days[days<month_start][-CONFIG['train_sessions']:]
        train=f[(f.date>=train_days[0])&(f.date<month_start)&(f.target_date<month_start)&f.target.notna()]
        test=candidate[candidate.date.dt.to_period('M')==month].copy()
        if test.empty: continue
        if train.date.nunique()<200: raise ValueError('insufficient training history')
        assert train.target_date.max()<test.date.min()
        fold_audit.append({'month':str(month),'train_start':str(train.date.min()),'train_last_feature':str(train.date.max()),'train_last_label':str(train.target_date.max()),'first_test':str(test.date.min()),'train_rows':len(train),'test_rows':len(test)})
        for name in models:
            cache=ROOT/f'{stage}-{month}-{name}.parquet'
            if cache.exists(): pred=pd.read_parquet(cache)
            else:
                pred=test[['date','code','name','close','target','next_return','next_open','next_volume','expected_next_date']].copy()
                if name=='reversal': pred['probability']=-test.r1.to_numpy() # ranking score, not probability
                else:
                    columns=V1_FEATURES if name=='v1_logit' else CLOSE_FEATURES
                    model=build_model(name)
                    with threadpool_limits(limits=3):
                        model.fit(train[columns],train.target)
                        pred['probability']=model.predict_proba(test[columns])[:,1]
                pred.to_parquet(cache,index=False)
            for day,g in pred.groupby('date'):
                picks=g.sort_values(['probability','code'],ascending=[False,True]).head(CONFIG['top']).copy()
                # Unresolved selected outcomes are an error, not silently removed winners/losers.
                if picks.target.isna().any(): raise ValueError(f'{day} {name}: selected outcome missing')
                picks['model']=name
                picks['filled']=(picks.next_open>0)&(picks.next_volume>0)
                picks['open_close_gross']=np.where(picks.filled,picks.close*(1+picks.next_return)/picks.next_open-1,0.)
                picks['open_close_net']=picks.open_close_gross-np.where(picks.filled,CONFIG['cost_assumption'],0.)
                all_picks.append(picks)
                known=g[g.target.notna()]
                daily={'date':day,'model':name,'n':len(picks),'hit':picks.target.mean(),'pool_hit':known.target.mean(),'close_return':picks.next_return.mean(),'open_close_gross':picks.open_close_gross.mean(),'open_close_net':picks.open_close_net.mean(),'unresolved_pool':int(g.target.isna().sum())}
                if name!='reversal':
                    daily['brier_all']=brier_score_loss(known.target,known.probability)
                    daily['auc_all']=roc_auc_score(known.target,known.probability) if known.target.nunique()==2 else np.nan
                all_daily.append(daily)
        print(f'{stage} {i+1}/{len(months)} {month} train={len(train)} test={len(test)}',flush=True)
        pd.DataFrame(all_daily).to_csv(ROOT/f'{stage}-daily.csv',index=False)
        pd.concat(all_picks,ignore_index=True).to_parquet(ROOT/f'{stage}-picks.parquet',index=False)
        pd.DataFrame(fold_audit).to_csv(ROOT/f'{stage}-folds.csv',index=False)
    return pd.DataFrame(all_daily)


def summary(d):
    result=[]
    for name,g in d.groupby('model'):
        g=g.sort_values('date')
        result.append({'model':name,'days':len(g),'picks':int(g.n.sum()),'hit_rate':float(g.hit.mean()),'pool_hit_rate':float(g.pool_hit.mean()),'excess_hit_pp':float(100*(g.hit-g.pool_hit).mean()),'mean_close_return':float(g.close_return.mean()),'mean_open_close_gross':float(g.open_close_gross.mean()),'mean_open_close_net_assumed_30bp':float(g.open_close_net.mean()),'mean_daily_auc_all':float(g.auc_all.mean()) if 'auc_all' in g else None,'mean_brier_all':float(g.brier_all.mean()) if 'brier_all' in g else None})
    return pd.DataFrame(result)


def block_ci(values):
    values=np.asarray(values);n=len(values);rng=np.random.default_rng(42);b=20
    starts=rng.integers(0,n,size=(3000,int(np.ceil(n/b))))
    idx=(starts[:,:,None]+np.arange(b))%n
    samples=values[idx.reshape(3000,-1)[:,:n]].mean(axis=1)
    return {'mean':float(values.mean()),'low95':float(np.quantile(samples,.025)),'high95':float(np.quantile(samples,.975))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','validation','holdout','report'])
    a=parser.parse_args()
    if a.stage=='prepare': prepare();return
    f=pd.read_parquet(ROOT/'features.parquet') if a.stage!='report' else None
    if a.stage=='validation':
        d=evaluate(f,'validation',MODELS)
        s=summary(d);s.to_csv(ROOT/'validation-summary.csv',index=False)
        candidates=s[s.model!='v1_logit'].sort_values(['hit_rate','model'],ascending=[False,True])
        selected=candidates.iloc[0].model
        selection={'selected':selected,'config':CONFIG,'validation':s.to_dict('records'),'feature_sha256':hashlib.sha256((ROOT/'features.parquet').read_bytes()).hexdigest(),'python':platform.python_version(),'pandas':pd.__version__,'sklearn':sklearn.__version__}
        dest=ROOT/'selection.json'
        if dest.exists(): raise FileExistsError('Frozen model selection already exists')
        dest.write_text(json.dumps(selection,ensure_ascii=False,indent=2))
        print(s.to_string(index=False),flush=True);print('FROZEN SELECTION',selected,flush=True)
    elif a.stage=='holdout':
        selected=json.loads((ROOT/'selection.json').read_text())['selected']
        d=evaluate(f,'holdout',list(dict.fromkeys(['v1_logit',selected])))
        s=summary(d);s.to_csv(ROOT/'holdout-summary.csv',index=False);print(s.to_string(index=False),flush=True)
    else:
        selected=json.loads((ROOT/'selection.json').read_text())['selected']
        d=pd.read_csv(ROOT/'holdout-daily.csv',parse_dates=['date'])
        wide=d.pivot(index='date',columns='model',values='hit')
        chosen=d[d.model==selected].set_index('date')
        cis={'selected_vs_v1_hit_difference':block_ci(wide[selected]-wide.v1_logit),'selected_vs_pool_hit_difference':block_ci(chosen.hit-chosen.pool_hit)}
        (ROOT/'confidence.json').write_text(json.dumps(cis,indent=2))
        d['year']=d.date.dt.year
        yearly=d.groupby(['year','model']).agg(days=('hit','size'),hit_rate=('hit','mean'),pool_hit_rate=('pool_hit','mean'),open_close_net=('open_close_net','mean')).reset_index()
        yearly.to_csv(ROOT/'holdout-yearly.csv',index=False)
        print(json.dumps(cis,indent=2));print(yearly.to_string(index=False))

if __name__=='__main__': main()
