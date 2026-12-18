"""Point-in-time financial/text features, learned hybrid model and decision policy.
No harvested-after-the-fact article is silently backdated into a historical test.
"""
from datetime import datetime,timezone,timedelta
import hashlib,json,math,re,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FINANCIAL=['per','pbr','eps','bps','dividendYieldRatio','marketValue']
NEGATIVE=['소송','정정신고서제출요구','사채원리금미지급','거래정지','횡령','배임','자금난','급락','유상증자','부도','default','fraud','liquidity crisis','funding crisis','plunge','selloff','sell-off','lawsuit']
POSITIVE=['자사주','배당확대','수주','실적개선','계약체결','buyback','raises guidance','record earnings','contract award']


def utc(value):
    x=pd.Timestamp(value)
    if x.tzinfo is None:raise ValueError('Timezone-aware timestamps required')
    return x.tz_convert('UTC')


def available(event):
    observed=utc(event['first_seen_at'])
    published=event.get('published_at')
    return max(observed,utc(published)) if published else observed


def identity(event):
    # Stable canonical publisher URL; syndicated cross-publisher duplicates remain visible.
    url=event['url'].split('#')[0]
    return hashlib.sha256((event['source']+'|'+url).encode()).hexdigest()


def store_events(path,events):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(path)
    con.execute('CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
    for event in events:
        event=dict(event);event['id']=identity(event)
        old=con.execute('SELECT payload FROM events WHERE id=?',(event['id'],)).fetchone()
        if old:
            previous=json.loads(old[0]);event['first_seen_at']=min(utc(previous['first_seen_at']),utc(event['first_seen_at'])).isoformat()
        event['available_at']=available(event).isoformat()
        con.execute('INSERT OR REPLACE INTO events VALUES (?,?)',(event['id'],json.dumps(event,ensure_ascii=False)))
    con.commit()
    records=[json.loads(row[0]) for row in con.execute('SELECT payload FROM events')]
    con.close();return records


def text_features(events,code,cutoff,hours=72):
    cutoff=utc(cutoff);start=cutoff-pd.Timedelta(hours=hours)
    selected=[]
    for event in events:
        if event.get('scope')!='market' and str(code) not in event.get('codes',[]):continue
        at=available(event)
        if not start<=at<=cutoff:continue
        # Old re-discovered news is not fresh news merely because the crawler just found it.
        if event.get('published_at') and utc(event['published_at'])<start:continue
        selected.append(event)
    unique={e['id'] if 'id' in e else identity(e):e for e in selected}
    selected=sorted(unique.values(),key=lambda e:utc(e.get('published_at') or e['first_seen_at']),reverse=True)
    selected=[e for e in selected if e.get('scope')!='market'][:20]+[e for e in selected if e.get('scope')=='market'][:10]
    text=' '.join((e.get('title','')+' '+e.get('summary','')).strip() for e in selected)
    lower=text.lower()
    return {'news_text':text,'news_urls':json.dumps([e['url'] for e in selected[:10]],ensure_ascii=False),'news_source_names':'|'.join(sorted({e['source'] for e in selected})),'news_count':len(selected),'news_negative_flags':sum(term in lower for term in NEGATIVE),'news_positive_flags':sum(term in lower for term in POSITIVE),'company_release_count':sum(e.get('kind')=='company_release' for e in selected),'foreign_news_count':sum(e.get('language')=='en' for e in selected),'news_source_count':len({e['source'] for e in selected})}


def financial_features(snapshots,code,cutoff,max_age_days=120):
    cutoff=utc(cutoff)
    valid=[s for s in snapshots if str(s['code'])==str(code) and utc(s['observed_at'])<=cutoff]
    if not valid:return {**{f'fin_{k}':np.nan for k in FINANCIAL},'financial_age_days':np.nan,'financial_available':0,'financial_source':''}
    latest=max(valid,key=lambda s:utc(s['observed_at']))
    age=(cutoff-utc(latest['observed_at'])).total_seconds()/86400
    values=latest.get('metrics',{}) if age<=max_age_days else {}
    return {**{f'fin_{k}':values.get(k,np.nan) for k in FINANCIAL},'financial_age_days':age,'financial_available':int(bool(values)),'financial_source':latest.get('source','')}


def join_context(rows,events,snapshots):
    result=[]
    for row in rows.to_dict('records'):
        cutoff=row['prediction_cutoff']
        result.append({**row,**text_features(events,str(row['code']),cutoff),**financial_features(snapshots,str(row['code']),cutoff)})
    return pd.DataFrame(result)


def fit_hybrid(train,numeric_columns,min_news_days=60,min_news_rows=200):
    """Only authentic as-of text with known outcomes is allowed to train this branch."""
    forbidden={'target','label_available_at','prediction_cutoff','next_return','today_close','today_high','open_close_net'}
    if forbidden.intersection(numeric_columns):raise ValueError('Outcome/availability columns cannot be model predictors')
    active=train[train.news_count>0]
    days=pd.to_datetime(active.prediction_cutoff,utc=True).dt.tz_convert('Asia/Seoul').dt.date.nunique()
    if len(active)<min_news_rows or days<min_news_days:
        raise ValueError(f'Insufficient point-in-time text history: {len(active)} rows/{days} days; need {min_news_rows}/{min_news_days}. Do not label a price-only fit as multimodal.')
    if not (pd.to_datetime(train.label_available_at,utc=True)>pd.to_datetime(train.prediction_cutoff,utc=True)).all():
        raise ValueError('Outcome must follow prediction cutoff')
    numeric=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())])
    features=ColumnTransformer([('numeric',numeric,numeric_columns),('text',TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=2,max_features=20000),'news_text')])
    model=Pipeline([('features',features),('classifier',LogisticRegression(C=.1,max_iter=500,solver='liblinear',random_state=42))])
    model.fit(train,train.target)
    return model


def recommendation_policy(frame,min_probability=.6,min_spread=.02):
    """Keep the requested ranking, but never manufacture positive recommendations."""
    x=frame.copy()
    if x.empty:return x
    spread=float(x.probability.max()-x.probability.min())
    reasons=[];eligible=[]
    for row in x.to_dict('records'):
        why=[]
        if row['probability']<min_probability:why.append('low_probability')
        if spread<min_spread:why.append('weak_cross_section_separation')
        if not row.get('out_of_time_validated',False):why.append('model_not_validated')
        if not row.get('point_in_time_data_verified',False):why.append('data_not_verified')
        expected=row.get('expected_net_return')
        if expected is None or not np.isfinite(expected) or expected<=0:why.append('no_positive_net_return_evidence')
        if row.get('global_risk_alert',False):why.append('global_risk_alert')
        eligible.append(not why);reasons.append('|'.join(why))
    x['recommendation_eligible']=eligible;x['decision_reason']=reasons
    return x


def can_promote(evidence):
    return bool(evidence.get('point_in_time_verified') and evidence.get('separate_final_period') and evidence.get('news_ablation_completed') and evidence.get('min_days',0)>=60 and evidence.get('min_predictions',0)>=1000 and evidence.get('paired_precision_difference_lower95',-1)>0 and evidence.get('mean_net_return',-1)>0)
