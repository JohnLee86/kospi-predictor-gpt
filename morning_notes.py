from pathlib import Path
import json
from hashlib import sha256

def notes(date,root=Path('nightly_experiments')):
    paths=sorted(root.glob('*/morning_'+date+'.txt'))
    digest=root/('digest_'+date+'.json')
    if digest.exists():
        data=json.loads(digest.read_text())
        if all((root/p).is_file() and sha256((root/p).read_bytes()).hexdigest()==h for p,h in data['included'].items()):
            yield data['summary']
            paths=[p for p in paths if str(p.relative_to(root)) not in data['included']]
    for p in paths:
        yield p.read_text().strip()
