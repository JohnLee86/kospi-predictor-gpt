"""Shadow immutable content versions. Snapshot observation, never first_seen, dates a revision."""
import hashlib,json,sqlite3
from pathlib import Path
from multimodal import utc

def ingest(db,events,observed_at):
 observed=utc(observed_at).isoformat();con=sqlite3.connect(db)
 con.execute('CREATE TABLE IF NOT EXISTS versions(event_id TEXT, content_hash TEXT, observed_at TEXT, payload TEXT, PRIMARY KEY(event_id,content_hash,observed_at))')
 added=0
 for e in events:
  payload={k:e.get(k) for k in ['title','summary','published_at','codes','source','url','scope','kind','language']}
  digest=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest();eid=e.get('id') or e['url']
  old=con.execute('SELECT content_hash FROM versions WHERE event_id=? AND observed_at<=? ORDER BY observed_at DESC LIMIT 1',(eid,observed)).fetchone()
  if old and old[0]==digest:continue
  con.execute('INSERT OR IGNORE INTO versions VALUES(?,?,?,?)',(eid,digest,observed,json.dumps(e,ensure_ascii=False)));added+=1
 con.commit();con.close();return added

def asof(db,cutoff):
 at=utc(cutoff).isoformat();con=sqlite3.connect(db);rows=con.execute('SELECT event_id,payload,observed_at FROM versions WHERE observed_at<=? ORDER BY observed_at',(at,)).fetchall();con.close();found={}
 for eid,payload,observed in rows:
  e=json.loads(payload)
  if e.get('published_at') and utc(e['published_at'])>utc(cutoff):continue
  e['content_observed_at']=observed;found[eid]=e
 return list(found.values())

if __name__=='__main__':
 out=Path('nightly_experiments/2026-12-13_versions');out.mkdir(parents=True,exist_ok=True);runs=[]
 for p in sorted(Path('context_data').glob('*/events.json')):
  manifest=json.loads((p.parent/'manifest.json').read_text());n=ingest(out/'versions.sqlite',json.loads(p.read_text()),manifest['observed_at']);runs.append({'run':p.parent.name,'content_versions_added':n,'observed_at':manifest['observed_at']})
 con=sqlite3.connect(out/'versions.sqlite');total=con.execute('SELECT count(*) FROM versions').fetchone()[0];changed=con.execute('SELECT count(*) FROM (SELECT event_id FROM versions GROUP BY event_id HAVING count(DISTINCT content_hash)>1)').fetchone()[0];con.close()
 (out/'result.json').write_text(json.dumps({'runs':runs,'stored_versions':total,'events_with_changed_content':changed,'mode':'shadow only; collector unchanged','promoted':False,'limitation':'Reconstructed from saved snapshots; changes between snapshots cannot be recovered. No model accuracy claim.'},indent=2));print(total,changed)
