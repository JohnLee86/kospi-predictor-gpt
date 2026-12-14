import unittest,pandas as pd
from training_eligibility import eligible_history
class EligibilityTest(unittest.TestCase):
 def test_certification_and_future_labels(self):
  f=pd.DataFrame({'prediction_cutoff':['2026-12-14T00:00:00Z']*3,'label_available_at':['2026-12-14T08:00:00Z','2026-12-14T08:00:00Z','2026-12-16T08:00:00Z'],'regular_session_verified':[True,False,True]})
  self.assertEqual(eligible_history(f,'2026-12-15T00:00:00Z').index.tolist(),[0])
 def test_missing_certification(self):
  f=pd.DataFrame({'prediction_cutoff':['2026-12-14T00:00:00Z'],'label_available_at':['2026-12-14T08:00:00Z']});self.assertTrue(eligible_history(f,'2026-12-15T00:00:00Z').empty)
