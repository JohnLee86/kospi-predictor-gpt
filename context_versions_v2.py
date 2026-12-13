"""Order-independent snapshot ledger, rejects ambiguous same-time content."""
import hashlib,json,sqlite3
from pathlib import Path
from multimodal import utc

def ingest(db,events,observed_at):
 at=utc(observed_at).isoformat();con=sqlite3.connect(db)
 try:
  con.execute('CREATE TABLE IF NOT EXISTS snapshots(event_id TEXT, observed_at TEXT, hash TEXT, payload TEXT, PRIMARY KEY(event_id,observed_at))')
  with con:
   for e in events:
    eid=e.get('id') or e['url'];payload={k:e.get(k) for k in ['title','summary','published_at','codes','source','url','scope','kind','language']};h=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    old=con.execute('SELECT hash FROM snapshots WHERE event_id=? AND observed_at=?',(eid,at)).fetchone()
    if old and old[0]!=h:raise ValueError('Ambiguous content at identical observation timestamp')
    con.execute('INSERT OR IGNORE INTO snapshots VALUES(?,?,?,?)',(eid,at,h,json.dumps(e,ensure_ascii=False)))
 finally:con.close()

def asof(db,cutoff):
 at=utc(cutoff);con=sqlite3.connect(db);rows=con.execute('SELECT event_id,observed_at,payload FROM snapshots WHERE observed_at<=? ORDER BY observed_at',(at.isoformat(),)).fetchall();con.close();found={}
 for eid,observed,payload in rows:
  e=json.loads(payload)
  if e.get('published_at') and utc(e['published_at'])>at:continue
  e['content_observed_at']=observed;found[eid]=e
 return [found[k] for k in sorted(found)]

if __name__=='__main__':
 out=Path('nightly_experiments/2026-12-13_versions_v2');out.mkdir(parents=True,exist_ok=True);paths=sorted(Path('context_data').glob('*/events.json'));runs=[]
 for p in reversed(paths):
  m=json.loads((p.parent/'manifest.json').read_text());ingest(out/'snapshots.sqlite',json.loads(p.read_text()),m['observed_at']);runs.append({'run':p.parent.name,'observed_at':m['observed_at']})
 latest=json.loads((paths[-1].parent/'manifest.json').read_text())['observed_at'];count=len(asof(out/'snapshots.sqlite',latest));(out/'result.json').write_text(json.dumps({'experiment':'reverse_order_snapshot_replay_v2','runs':runs,'latest_asof_events':count,'conflict_policy':'reject same-time differing content','promoted':False,'mode':'shadow data infrastructure, no price model experiment or accuracy claim'},indent=2));print(count)
