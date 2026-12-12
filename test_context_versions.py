import tempfile,unittest
from pathlib import Path
from context_versions import ingest,asof
class VersionsTest(unittest.TestCase):
 def test_revision_never_backdated(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'v.sqlite';e={'id':'a','url':'https://example.org/a','title':'original','first_seen_at':'2026-12-10T00:00:00Z','published_at':'2026-12-10T00:00:00Z'}
   ingest(p,[e],'2026-12-10T01:00:00Z');e['title']='corrected';ingest(p,[e],'2026-12-11T01:00:00Z')
   self.assertEqual(asof(p,'2026-12-10T02:00:00Z')[0]['title'],'original')
   self.assertEqual(asof(p,'2026-12-11T02:00:00Z')[0]['title'],'corrected')
   self.assertEqual(asof(p,'2026-12-09T02:00:00Z'),[])
   self.assertEqual(ingest(p,[e],'2026-12-12T01:00:00Z'),0)
