"""Conservative shadow availability for revised payloads. Never mutate original rows."""
from pathlib import Path
import json
from multimodal import utc
from session_audit import audit
from version_floor import floors
if __name__=='__main__':
    out=Path('nightly_experiments/2026-12-30_neighbors')
    run=Path(Path('context_data/latest_run.txt').read_text().strip())
    prior=Path('context_data/20261229T131326Z')
    results=json.loads((out/'result.json').read_text())
    if isinstance(results,list): results={r["name"]:{k:v for k,v in r.items() if k not in ("name","split")} for r in results}
    (out/'metrics.json').write_text(json.dumps(results,indent=2))
    (out/'result.json').write_text(json.dumps([dict(name=k,split=v['net'],**v) for k,v in results.items()],indent=2))
    audit(run,prior,out)
    def snapshots():
        for p in [Path('context_data/20261228T200629Z'),prior,run]:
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
    from observation_audit import conflicts
    from collections import Counter
    raw=json.loads((run/'observations.json').read_text())
    conflicts_by_id=conflicts(raw)
    assert conflicts_by_id==json.loads((run/'observation_conflicts.json').read_text())
    report=dict(observations=len(raw),conflicts=len(conflicts_by_id),conflict_fields=Counter(k for v in conflicts_by_id.values() for k in v),unknown_publication=sum(not e['published_at'] for e in raw),source_types=Counter((e['language']+'_'+e['kind']) for e in raw))
    (out/'raw_audit.json').write_text(json.dumps(report,indent=2))
    print(report)
    from association_shadow import classify
    import csv
    names={r['code']:r['name'] for r in csv.DictReader(open('daily_forecasts/2026-12-16/ensemble_forecast.csv'))}
    review_rows=classify(raw,names)
    assert len(review_rows)==len(conflicts_by_id)
    (run/'link_candidates.json').write_text(json.dumps(review_rows,ensure_ascii=False))
    summary=Counter(r['status'] for r in review_rows.values())
    (out/'link_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)
    from conflict_impact import compare
    cutoff=json.loads((run/'manifest.json').read_text())['observed_at']
    impact=compare(rows,set(conflicts_by_id),names,cutoff)
    (run/'conflict_impact.json').write_text(json.dumps(impact))
    impact_summary=dict(cutoff=cutoff,companies=len(impact),text_changed=sum(i['text_changed'] for i in impact),risk_changed=sum(i['risk_changed'] for i in impact),fewer_items=sum(i['before']>i['after'] for i in impact))
    (out/'impact.json').write_text(json.dumps(impact_summary,indent=2))
    print(impact_summary)
    from scope_review import measure
    scope_result,detail=measure(rows,conflicts_by_id,names,cutoff)
    (run/'scope_detail.json').write_text(json.dumps(detail))
    (out/'scope.json').write_text(json.dumps(scope_result,indent=2))
    print(scope_result)
