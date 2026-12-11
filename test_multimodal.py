import tempfile,unittest
from pathlib import Path
import pandas as pd
from multimodal import text_features,financial_features,recommendation_policy,can_promote,store_events,fit_hybrid
from collect_context import number

class MixedDataTests(unittest.TestCase):
    def event(self,**updates):
        e={'title':'대동 소송 공시','summary':'','url':'https://example.test/a','source':'DART','kind':'company_release','language':'ko','scope':'company','codes':['000490'],'published_at':'2026-12-10T00:00:00+00:00','first_seen_at':'2026-12-11T09:00:00+00:00'}
        e.update(updates);return e
    def test_article_found_after_forecast_cannot_be_backdated(self):
        x=text_features([self.event()],'000490','2026-12-11T00:00:00+00:00')
        self.assertEqual(x['news_count'],0)
    def test_company_linking_does_not_assign_news_to_another_issuer(self):
        e=self.event(first_seen_at='2026-12-10T01:00:00+00:00')
        self.assertEqual(text_features([e],'005930','2026-12-11T00:00:00+00:00')['news_count'],0)
    def test_first_observation_survives_repeat_collection(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'events.sqlite';store_events(p,[self.event()])
            result=store_events(p,[self.event(first_seen_at='2026-12-12T09:00:00+00:00')])
            self.assertEqual(len(result),1);self.assertEqual(pd.Timestamp(result[0]['first_seen_at']),pd.Timestamp('2026-12-11T09:00:00Z'))
    def test_financial_snapshot_cannot_leak_into_earlier_dates(self):
        rows=[{'code':'000490','observed_at':'2026-12-11T09:00:00Z','metrics':{'per':10}}]
        self.assertEqual(financial_features(rows,'000490','2026-12-11T00:00:00Z')['financial_available'],0)
    def test_all_subfifty_candidates_are_not_forced_recommendations(self):
        f=pd.DataFrame({'probability':[.4526,.4520],'out_of_time_validated':[True,True],'point_in_time_data_verified':[True,True],'expected_net_return':[.01,.01]})
        self.assertFalse(recommendation_policy(f).recommendation_eligible.any())
    def test_no_promotion_from_accuracy_alone(self):
        self.assertFalse(can_promote({'accuracy':.99}))
    def test_small_text_dataset_cannot_be_labelled_trained_hybrid(self):
        f=pd.DataFrame({'news_count':[1],'prediction_cutoff':['2026-12-11T00:00:00Z']})
        with self.assertRaisesRegex(ValueError,'Insufficient'):fit_hybrid(f,['x'])
    def test_text_and_numeric_pipeline_fits_and_scores(self):
        import numpy as np
        dates=pd.date_range('2026-01-01',periods=60,tz='UTC')
        frame=pd.DataFrame({'prediction_cutoff':np.repeat(dates,4),'news_count':[1]*240,'news_text':['실적 개선 record earnings','소송 우려 funding crisis']*120,'r1':[.01,-.01]*120,'fin_per':[10.,20.]*120,'target':[1,0]*120})
        frame['label_available_at']=frame.prediction_cutoff+pd.Timedelta(days=1)
        model=fit_hybrid(frame,['r1','fin_per','news_count'])
        p=model.predict_proba(frame.iloc[:4])[:,1]
        self.assertEqual(len(p),4);self.assertTrue(np.isfinite(p).all())
        self.assertGreater(len(model.named_steps['features'].named_transformers_['text'].vocabulary_),0)

    def test_korean_financial_units(self):
        self.assertEqual(number('9.34배'),9.34);self.assertEqual(number('5,795원'),5795)
        self.assertEqual(number('9조 5,174억'),9e12+5174e8)
        self.assertIsNone(number('N/A'))

if __name__=='__main__':unittest.main()
