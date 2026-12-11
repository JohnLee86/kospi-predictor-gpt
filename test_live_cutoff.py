import tempfile
import unittest
from pathlib import Path
import pandas as pd
from predictor import demo
from research import prepare

class LiveCutoffTests(unittest.TestCase):
    def test_live_cutoff_includes_latest_close_without_future_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'demo.csv';demo(path)
            p=pd.read_csv(path,dtype={'code':str},parse_dates=['date'])
            dates=sorted(p.date.unique())
            mapping=dict(zip(dates,pd.bdate_range('2026-01-02',periods=len(dates))))
            p['date']=p.date.map(mapping)
            old=prepare(p,save=False)
            new=prepare(p,save=False,end='2026-12-10')
            self.assertEqual(old.date.max(),pd.Timestamp('2026-12-09'))
            self.assertEqual(new.date.max(),pd.Timestamp('2026-12-10'))
            self.assertTrue((new.date<=pd.Timestamp('2026-12-10')).all())
            self.assertTrue(new.loc[new.date==pd.Timestamp('2026-12-10'),'target'].isna().all())

if __name__=='__main__':unittest.main()
