import unittest
from financial_snapshot_merge import merge_asof
class MergeTests(unittest.TestCase):
 def test_cross_batch_and_future(self):
  a={'code':'001','observed_at':'2026-12-14T00:00:00Z','value':1};b={'code':'002','observed_at':'2026-12-14T01:00:00Z','value':2};future={'code':'001','observed_at':'2026-12-16T01:00:00Z','value':9}
  self.assertEqual(merge_asof([future,b,a],'2026-12-15T00:00:00Z'),[a,b]);self.assertEqual(merge_asof([a,b,future],'2026-12-15T00:00:00Z'),[a,b])
