import json,hashlib
from morning_notes import notes
def test_preserve_added_or_revised(tmp_path):
    for name in ['a','b']:
        (tmp_path/name).mkdir()
        (tmp_path/name/'morning_2026-12-21.txt').write_text(name)
    (tmp_path/'digest_2026-12-21.json').write_text(json.dumps(dict(summary='brief',included={'a/morning_2026-12-21.txt':hashlib.sha256(b'a').hexdigest()})))
    assert list(notes('2026-12-21',tmp_path))==['brief','b']
    (tmp_path/'a/morning_2026-12-21.txt').write_text('new')
    assert list(notes('2026-12-21',tmp_path))==['new','b']
