import tempfile,unittest
from pathlib import Path
from context_versions_v2 import ingest,asof
class SnapshotTests(unittest.TestCase):
 def test_order_conflict_and_idempotence(self):
  with tempfile.TemporaryDirectory() as d:
   a=Path(d)/'a';b=Path(d)/'b';old={'id':'x','title':'old'};new={'id':'x','title':'new'};t1='2026-12-12T00:00:00Z';t2='2026-12-13T00:00:00Z'
   for p,seq in [(a,[(old,t1),(new,t2)]),(b,[(new,t2),(old,t1)])]:
    for e,t in seq:ingest(p,[e],t)
   self.assertEqual(asof(a,t1),asof(b,t1));self.assertEqual(asof(a,t2),asof(b,t2));ingest(a,[new],t2)
   with self.assertRaises(ValueError):ingest(a,[old],t2)
   self.assertEqual(asof(a,t2)[0]['title'],'new')
