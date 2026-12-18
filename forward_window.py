"""KST forward folds with time-aware, certified labels and untouched final dates."""
import pandas as pd
from training_eligibility import eligible_history

def aware(v):
    try:return pd.Timestamp(v).tzinfo is not None
    except (ValueError,TypeError):return False

def windows(raw,now):
    x=raw.copy()
    for col in ['prediction_cutoff','label_available_at']:
        x[col]=pd.to_datetime(x[col].where(x[col].map(aware)),format='mixed',utc=True,errors='coerce')
    x['day']=x.prediction_cutoff.dt.tz_convert('Asia/Seoul').dt.date
    eligible=eligible_history(x,now)
    point=eligible.get('point_in_time_data_verified',pd.Series(False,index=eligible.index)).eq(True)
    eligible=eligible[point & eligible.target.isin([0,1])].copy()
    if 'forecast_date' in eligible:
        eligible=eligible[eligible.day.astype(str)==eligible.forecast_date.astype(str)]
    # No shrinking a frozen day's denominator, no duplicate symbols.
    g=eligible.groupby('day')
    ok=g.size().eq(100)&g.code.nunique().eq(100)&x.groupby('day').size().eq(100)
    eligible=eligible[eligible.day.isin(ok[ok].index)]
    days=sorted(eligible.day.unique())
    report=dict(raw_days=int(x.day.nunique()),raw_rows=len(x),eligible_days=len(days),eligible_rows=len(eligible),min_training_days=60,validation_days=20,held_out_days=60,auto_promoted=False)
    if len(days)<140:return report,None
    train=eligible[eligible.day<days[-80]]
    val=eligible[(eligible.day>=days[-80])&(eligible.day<days[-60])]
    final=eligible[eligible.day>=days[-60]]
    if train.label_available_at.max()>=val.prediction_cutoff.min() or val.label_available_at.max()>=final.prediction_cutoff.min():
        raise ValueError('Overlapping forward outcomes')
    report.update(training_days=train.day.nunique(),final_start=str(days[-60]))
    return report,(train,val)
