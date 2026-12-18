"""Quarantine mixed feeds outside production. Use actual retry observation time."""
from pathlib import Path
from collect_context import ET,parse_date
from multimodal import available
import json

def separate(raw,name,code,observed):
    tree=ET.fromstring(raw)
    if tree.findtext('./channel/title')!=f'DART : (유가){name}의 공시':raise ValueError('Unexpected channel')
    rows=[]
    for item in tree.findall('.//item'):
        title=item.findtext('title') or ''
        e=dict(title=title,url=item.findtext('link'),first_seen_at=observed,published_at=parse_date(item.findtext('pubDate')))
        ok=title.startswith(f'(유가){name} - ') and bool(e['published_at'] and e['url'])
        e.update(codes=[code] if ok else [],status='shadow_match' if ok else 'quarantine',available_at=available(e).isoformat() if ok else None)
        rows.append(e)
    return rows
if __name__=='__main__':
    root=Path('context_data/20261218T130438Z')
    stamp=json.loads((root/'kakao_observed.json').read_text())['observed_at']
    rows=separate((root/'kakao_review.xml').read_bytes(),'카카오','035720',stamp)
    (root/'kakao_review.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print([r['status'] for r in rows])
