"""Compare frozen morning pool using provider bars; no session certification."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from evaluate_daily import fetch
out=Path('daily_forecasts/2026-12-15/selected100_evaluation');raw=out/'comparison_raw';raw.mkdir(parents=True,exist_ok=True)
f=pd.read_csv('daily_forecasts/2026-12-15/ensemble_forecast.csv',dtype={'code':str})
def get(r):
 code,bar,_,url=fetch(r['code'],'2026-12-15',raw);return {'code':code,'base':r['close'],'close':bar['close'],'high':bar['high'],'return_pct':100*(bar['close']/r['close']-1),'up':bar['close']>r['close'],'source':url}
with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(get,f.to_dict('records')))
pd.DataFrame(rows).to_csv(out/'same_pool_comparison.csv',index=False)
r={'pool_count':len(rows),'pool_up_rate':sum(r['up'] for r in rows)/len(rows),'pool_equal_weight_change_pct':sum(r['return_pct'] for r in rows)/len(rows),'scope':'same frozen 300 liquidity candidates; not entire market','market_index_status':'not independently verified','regular_session_verified':False};(out/'comparison.json').write_text(json.dumps(r,indent=2))

