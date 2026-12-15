"""Price-only reversal shadow; reused final explicitly disqualifies promotion."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def run():
 out=Path('nightly_experiments/2026-12-16_twoday');x=pd.read_parquet('research_data/prices.parquet').sort_values(['code','date']);g=x.groupby('code')
 for n in [1,5,20]:x['r'+str(n)]=g.close.pct_change(n,fill_method=None)
 x['label_date']=g.date.shift(-1);x['next_net']=g.close.shift(-1)/g.open.shift(-1)-1-.003;x['target']=(g.close.shift(-1)>x.close).astype(int);x['liq']=x.close*x.volume
 x=x.replace([np.inf,-np.inf],np.nan).dropna(subset=['r1','r5','r20','next_net']);x=x[(x.liq>1e9)&(x.volume>0)]
 x=x.sort_values(['date','liq'],ascending=[True,False]).groupby('date').head(300)
 train=x[(x.date<'2019-01-01')&(x.label_date<'2019-01-01')];val=x[(x.date>='2019-01-01')&(x.date<'2024-01-01')&(x.label_date<'2024-01-01')];final=x[x.date>='2024-01-01']
 cols=['r1','r5','r20'];model=LogisticRegression(max_iter=200,C=.1).fit(train[cols],train.target)
 rows=[]
 for split,f in [('validation',val),('reused_final',final)]:
  f=f.copy();f['p']=model.predict_proba(f[cols])[:,1];a=f.sort_values(['date','p'],ascending=[True,False]).groupby('date').head(100)
  d=a.groupby('date').next_net.mean().to_frame('net');d['pool_net']=f.groupby('date').next_net.mean();d.to_csv(out/(split+'_price_daily.csv'))
  delta=(d.net-d.pool_net).to_numpy();rng=np.random.default_rng(161205);boot=[]
  for _ in range(1000):
   starts=rng.integers(len(delta),size=(len(delta)+19)//20);ix=np.concatenate([(s+np.arange(20))%len(delta) for s in starts])[:len(delta)];boot.append(delta[ix].mean())
  rows.append({'split':split,'days':len(d),'auc':float(roc_auc_score(f.target,f.p)),'net':float(d.net.mean()),'same_pool_net':float(d.pool_net.mean()),'excess_block20_ci95':np.quantile(boot,[.025,.975]).tolist(),'abstention':0})
 result={'experiment':'regularized_three_return_price_shadow_v1','train_rows':len(train),'rows':rows,'promoted':False,'limits':['Previously inspected final is reused, not independent','No point-in-time historical news or financial ablation','Survivorship and provider session definitions unverified','No index benchmark; same liquidity pool only','Boundary labels purged; exploratory only; no deployment']}
 (out/'price_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
