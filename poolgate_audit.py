"""Conservative shadow availability for revised payloads. Never mutate original rows."""
from pathlib import Path
import json
from multimodal import utc
from session_audit import audit
from version_floor import floors
if __name__=='__main__':
    out=Path('nightly_experiments/2026-12-19_poolgate')
    run=Path(Path('context_data/latest_run.txt').read_text().strip())
    prior=Path('context_data/20261218T170350Z')
    audit(run,prior,out)
    def snapshots():
        for p in [Path('context_data/20261218T130438Z'),prior,run]:
            yield json.loads((p/'manifest.json').read_text())['observed_at'],json.loads((p/'events.json').read_text())
    times=floors(snapshots())
    (run/'shadow_available.json').write_text(json.dumps(times))
    rows=json.loads((run/'events.json').read_text())
    summary=dict(held_missing_publication=sum(v is None for v in times.values()),later_than_original=sum(bool(times[e['id']]) and utc(times[e['id']])>utc(e['available_at']) for e in rows),note='Three snapshots only. First snapshot is a conservative floor even for unchanged historical content. Not production features.')
    (out/'version_floor.json').write_text(json.dumps(summary,indent=2))
    print(summary)
    from bilingual_screen import screen
    groups=screen(rows)
    (run/'bilingual_flags.json').write_text(json.dumps(groups))
    summary['bilingual_entity_date_percent_groups']=len(groups)
    (out/'version_floor.json').write_text(json.dumps(summary,indent=2))
    print(len(groups))
    from observation_audit import review
    flags,counts=review(json.loads((prior/'events.json').read_text()),rows)
    (run/'change_categories.json').write_text(json.dumps(flags))
    (out/'changes.json').write_text(json.dumps(counts,indent=2))
    print(counts)
