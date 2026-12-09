"""Use the validation-selected model, with a frozen research configuration."""
import argparse
import json
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from research import ROOT, CONFIG, CLOSE_FEATURES, V1_FEATURES, build_model


def main():
    p=argparse.ArgumentParser();p.add_argument('--asof',required=True);a=p.parse_args()
    day=pd.Timestamp(a.asof)
    f=pd.read_parquet(ROOT/'features.parquet')
    selection=json.loads((ROOT/'selection.json').read_text())
    selected=selection['selected']
    historical=sorted(f.loc[f.date<day,'date'].unique())[-CONFIG['train_sessions']:]
    if not historical: raise ValueError('No training data')
    train=f[(f.date>=historical[0])&(f.date<day)&(f.target_date<=day)&f.target.notna()]
    test=f[(f.date==day)&f.eligible].copy()
    if test.empty: raise ValueError('No candidates on requested day')
    if selected=='reversal': test['score']=-test.r1
    else:
        model=build_model(selected)
        with threadpool_limits(limits=3):
            model.fit(train[CLOSE_FEATURES],train.target)
            test['score']=model.predict_proba(test[CLOSE_FEATURES])[:,1]
    dest=ROOT/f'forecast-{a.asof}.csv'
    if dest.exists(): raise FileExistsError('Existing forecasts are immutable')
    test=test.sort_values(['score','code'],ascending=[False,True]).head(CONFIG['top'])
    test[['date','code','name','close','score']].to_csv(dest,index=False)
    print('Validation-selected model:',selected)
    print('Score is a probability estimate only for probabilistic models; reversal is a rank score.')
    print(test[['code','name','score']].to_string(index=False))

if __name__=='__main__':main()
