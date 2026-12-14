"""Merge per-company snapshots across completed collection batches as of cutoff."""
import json
from pathlib import Path
from multimodal import utc

def merge_asof(snapshots,cutoff):
 at=utc(cutoff);best={}
 for s in snapshots:
  observed=utc(s['observed_at'])
  if observed>at:continue
  key=str(s['code']);old=best.get(key)
  if old is None or observed>utc(old['observed_at']):best[key]=s
 return [best[k] for k in sorted(best)]

if __name__=='__main__':
 from datetime import datetime,timezone
 out=Path('nightly_experiments/2026-12-15_snapshotmerge');out.mkdir(parents=True,exist_ok=True);snap=[];runs=[]
 for p in sorted(Path('context_data').glob('*/financial_snapshots.json')):
  snap.extend(json.loads(p.read_text()));runs.append(str(p.parent))
 cutoff=datetime.now(timezone.utc).isoformat();merged=merge_asof(snap,cutoff);(out/'financial_snapshots.json').write_text(json.dumps(merged,ensure_ascii=False,indent=2));latest=json.loads(sorted(Path('context_data').glob('*/financial_snapshots.json'))[-1].read_text())
 (out/'result.json').write_text(json.dumps({'experiment':'point_in_time_cross_batch_financial_merge_v1','cutoff':cutoff,'source_snapshots':len(snap),'latest_single_run_companies':len(latest),'merged_companies':len(merged),'runs':runs,'promoted':False,'integrated_into_ops_runner':False,'limits':['Observation time only; reporting period and original financial disclosure time unverified','No historical financial backfill','No predictive accuracy claim']},indent=2));print(len(merged))
