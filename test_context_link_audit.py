import unittest
from context_link_audit import inspect
class AuditTest(unittest.TestCase):
 def test_absent_and_present_name(self):
  base={'scope':'company','codes':['1'],'summary':'','first_seen_at':'2026-12-15T00:00:00Z','published_at':'2026-12-15T00:00:00Z','available_at':'2026-12-15T00:00:00Z'}
  rows=[dict(base,id='a',title='Unrelated company'),dict(base,id='b',title='삼성전자 announcement')]
  r=inspect(rows,{'1':'삼성전자'})
  self.assertEqual([x['id'] for x in r['lexical_link_suspects']],['a'])
  self.assertEqual(len(rows),2)
if __name__=='__main__':unittest.main()
