"""Conservative shadow availability for revised payloads. Never mutate original rows."""
from pathlib import Path
import json
from multimodal import utc
from session_audit import changes,audit

def floors(snapshots):
    last={}
    start={}
    prior=None
    for stamp,rows in snapshots:
        now=utc(stamp)
        if prior is not None and now<=prior: raise ValueError('Snapshot order')
        prior=now
        changed=changes(list(last.values()),rows)
        for e in rows:
            key=e['id']
            if key in changed or key not in last:start[key]=now
            last[key]=e
    return {k:max(start[k],utc(e['first_seen_at']),utc(e['published_at'])).isoformat() if e.get('published_at') else None for k,e in last.items()}

if __name__=='__main__':
    out=Path('nightly_experiments/2026-12-17_volume')
    run=Path(Path('context_data/latest_run.txt').read_text().strip())
    prior=Path('context_data/20261216T170220Z')
    audit(run,prior,out)
    def snapshots():
        for p in [Path('context_data/20261216T130326Z'),prior,run]:
            yield json.loads((p/'manifest.json').read_text())['observed_at'],json.loads((p/'events.json').read_text())
    times=floors(snapshots())
    (run/'shadow_available.json').write_text(json.dumps(times))
    rows=json.loads((run/'events.json').read_text())
    summary=dict(held_missing_publication=sum(v is None for v in times.values()),later_than_original=sum(bool(times[e['id']]) and utc(times[e['id']])>utc(e['available_at']) for e in rows),note='Three snapshots only. First snapshot is a conservative floor even for unchanged historical content. Not production features.')
    (out/'version_floor.json').write_text(json.dumps(summary,indent=2))
    print(summary)
