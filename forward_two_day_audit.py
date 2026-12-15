"""Two-day stability and PIT label audit; no model fitting or promotion."""
import json
from pathlib import Path
import pandas as pd
from multimodal import can_promote

def run():
 out=Path('nightly_experiments/2026-12-16_twoday');out.mkdir(parents=True,exist_ok=True)
 frames=[]
 for p in sorted(Path('ops_history').glob('*.json')):
  x=pd.read_json(p,dtype={'code':str});x['evaluation_date']=p.stem;frames.append(x)
 x=pd.concat(frames,ignore_index=True)
 assert not x.duplicated(['evaluation_date','code']).any()
 rows=[]
 for day,g in x.groupby('evaluation_date'):
  rows.append({'date':day,'n':len(g),'hit':float(g.target.mean()),'net':float(g.open_close_net.mean()),'abstention':float(1-g.recommendation_eligible.mean()),'certified_labels':int(g.regular_session_verified.eq(True).sum())})
 groups=[]
 for (day,risk),g in x.groupby(['evaluation_date','global_risk_alert']):
  groups.append({'date':day,'risk':bool(risk),'n':len(g),'hit':float(g.target.mean()),'net':float(g.open_close_net.mean())})
 result={'experiment':'two_day_forward_stability_and_label_certification_v1','days':rows,'risk_groups':groups,'can_promote':can_promote({}),'promoted':False,'date_block_ci':None,'limits':['Two dates cannot support reliable date-block inference or independent train/validation/final','No trained news ablation; no historical archive acquired','Net return uses recorded 30bps convention; provider session unverified','Risk groups descriptive; no threshold fitted','Market/same-pool results remain separate frozen close reports']}
 (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
