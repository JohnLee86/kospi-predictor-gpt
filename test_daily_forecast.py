import unittest
import pandas as pd
from daily_forecast import merge_recent

class DailyForecastInputTests(unittest.TestCase):
    def test_finalized_overlap_replaces_old_close_without_future_rows(self):
        raw=pd.DataFrame({'date':pd.to_datetime(['2026-12-08','2026-12-09']),'code':['000001']*2,'name':['example']*2,'close':[99.,100.],'open':[99.,100.],'high':[99.,100.],'low':[99.,100.],'volume':[100,100]})
        q=pd.DataFrame({'date':pd.to_datetime(['2026-12-09','2026-12-10','2026-12-11']),'code':['000001']*3,'close':[100.5,101.,80.],'open':[100.,100.,100.],'high':[102.,102.,102.],'low':[99.,99.,79.],'volume':[200,300,400]})
        full,excluded=merge_recent(raw,q,pd.Timestamp('2026-12-10'))
        self.assertEqual(excluded,[])
        self.assertEqual(full.date.max(),pd.Timestamp('2026-12-10'))
        self.assertEqual(full.loc[full.date==pd.Timestamp('2026-12-09'),'close'].iloc[0],100.5)
        self.assertFalse(full.duplicated(['date','code']).any())

    def test_large_overlap_adjustment_excludes_unreconciled_new_bars(self):
        raw=pd.DataFrame({'date':pd.to_datetime(['2026-12-09']),'code':['000001'],'name':['example'],'close':[100.],'open':[100.],'high':[100.],'low':[100.],'volume':[100]})
        q=pd.DataFrame({'date':pd.to_datetime(['2026-12-09','2026-12-10']),'code':['000001']*2,'close':[50.,51.],'open':[50.,50.],'high':[51.,51.],'low':[49.,49.],'volume':[100,100]})
        full,excluded=merge_recent(raw,q,pd.Timestamp('2026-12-10'))
        self.assertEqual(excluded,['000001'])
        self.assertEqual(full.date.max(),pd.Timestamp('2026-12-09'))

if __name__=='__main__':unittest.main()
