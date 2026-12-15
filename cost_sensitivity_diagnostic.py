"""Frozen-list cost stress experiment; descriptive only, no fitted post-hoc rule."""
import json
from pathlib import Path
import pandas as pd

def run():
 out=Path('nightly_experiments/2026-12-16_cost_stress');out.mkdir(parents=True,exist_ok=True)
 x=pd.read_json('ops_history/2026-12-15.json',dtype={'code':str})
 assert len(x)==100 and x.code.nunique()==100
 rows=[]
 for bps in [10,30,50,100]:
  net=x.open_close_net+.003-bps/10000
  rows.append({'cost_bps':bps,'n':len(x),'net_return_mean':float(net.mean()),'positive_fraction':float((net>0).mean())})
 result={'experiment':'frozen100_open_close_cost_stress_v1','date':'2026-12-16','source_date':'2026-12-15','cost_scenarios':rows,'abstention_rate':float(1-x.recommendation_eligible.mean()),'prediction_days':1,'promoted':False,'limitations':['One provisional provider-label day; date-block confidence interval not estimable','No independent final split or historical news ablation; insufficient point-in-time history','Same-pool and market comparisons remain previous close evaluation; intraday cost comparison unavailable','No new threshold selected from observed outcomes; no validated improvement claim']}
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
