import unittest
import tempfile
from pathlib import Path
import pandas as pd
from predictor import demo, load, training_rows, predict, FEATURES

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        p = str(Path(cls.temp.name)/'demo.csv')
        demo(p)
        cls.f = load(p)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def test_unknown_labels_remain_unknown(self):
        latest = self.f[self.f.date == self.f.date.max()]
        self.assertTrue(latest.target.isna().all())

    def test_future_does_not_change_past_features(self):
        day = sorted(self.f.date.unique())[-20]
        a = self.f[self.f.date == day].sort_values('code')
        train = training_rows(self.f,day)
        self.assertTrue((train.target_date <= day).all())
        self.assertTrue((train.date < day).all())
        # Recompute features from raw rows ending on the cutoff.
        from predictor import features
        b = features(self.f[self.f.date <= day])[lambda x:x.date == day].sort_values('code')
        pd.testing.assert_frame_equal(a[FEATURES].reset_index(drop=True),b[FEATURES].reset_index(drop=True))

    def test_prediction_is_independent_of_future_outcomes(self):
        day = sorted(self.f.date.unique())[-10]
        first = predict(self.f,day)
        changed = self.f.copy()
        changed.loc[changed.target_date > day,'target'] = 1
        changed.loc[changed.date > day, FEATURES] = 999
        second = predict(changed,day)
        self.assertEqual(first.code.tolist(),second.code.tolist())
        self.assertEqual(first.probability.tolist(),second.probability.tolist())

if __name__ == '__main__': unittest.main()
