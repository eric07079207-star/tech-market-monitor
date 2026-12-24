import unittest
from datetime import datetime, timezone
from unittest.mock import patch
import pandas as pd
from src.price_quality import price_quality, choose_histories, complete_bars, expected_session, macro_quality
from scripts.check_refresh_freshness import needs_refresh


def frame(rows):
    return pd.DataFrame(rows, columns=['symbol','date','close'])

class PriceQualityTests(unittest.TestCase):
    def test_global_max_cannot_hide_stale_stock(self):
        rows=frame([('NVDA','2026-12-21',141),('TSLA','2026-12-22',390),('^VIX','2026-12-23',17)])
        result=price_quality(rows, expected='2026-12-22', symbols=['NVDA','TSLA','SPY'])
        self.assertFalse(result['ready'])
        self.assertEqual(result['blocked_symbols'],['NVDA','SPY'])
        self.assertEqual(result['by_symbol']['SPY']['status'],'missing')

    def test_partial_daily_bar_not_accepted(self):
        raw=frame([('NVDA','2026-12-22',134),('NVDA','2026-12-23',135)])
        actual=complete_bars(raw,'2026-12-22')
        self.assertEqual(len(actual),1)
        self.assertTrue(price_quality(actual,expected='2026-12-22',symbols=['NVDA'])['ready'])

    def test_retry_individually_and_preserve_other_history(self):
        old=frame([('NVDA','2026-12-20',140),('NVDA','2026-12-21',141),('TSLA','2026-12-21',390)])
        new=frame([('NVDA','2026-12-20',140),('NVDA','2026-12-21',141),('TSLA','2026-12-21',390),('TSLA','2026-12-22',388)])
        def retry(s):
            self.assertEqual(s,'NVDA')
            return frame([('NVDA','2026-12-20',140),('NVDA','2026-12-21',141),('NVDA','2026-12-22',134)])
        result,src=choose_histories(new,old,retry,'2026-12-22',symbols=['NVDA','TSLA'])
        self.assertEqual(src['NVDA'],'individual_retry')
        self.assertTrue(price_quality(result,expected='2026-12-22',symbols=['NVDA','TSLA'])['ready'])

    def test_retry_failure_retains_previous_and_blocks(self):
        old=frame([('NVDA','2026-12-18',137),('NVDA','2026-12-21',141)])
        new=frame([('NVDA','2026-12-22',134)])  # history truncated
        def retry(_): raise RuntimeError('source unavailable')
        result,src=choose_histories(new,old,retry,'2026-12-22',symbols=['NVDA'])
        self.assertEqual(len(result),2)
        self.assertEqual(src['NVDA'],'retained_cache_stale_after_retry')
        self.assertFalse(price_quality(result,expected='2026-12-22',symbols=['NVDA'])['ready'])

    def test_unclosed_global_max_can_be_discarded_without_losing_valid_history(self):
        old=frame([('NVDA','2026-12-21',141),('^VIX','2026-12-21',17),('^VIX','2026-12-23',18)])
        new=frame([('NVDA','2026-12-21',141),('NVDA','2026-12-22',134),('^VIX','2026-12-21',17),('^VIX','2026-12-22',18)])
        result,_=choose_histories(new,old,lambda s: pd.DataFrame(),'2026-12-22',symbols=['NVDA','^VIX'])
        self.assertEqual(result.date.max().date().isoformat(),'2026-12-22')
        self.assertTrue(price_quality(result,expected='2026-12-22',symbols=['NVDA','^VIX'])['ready'])

    def test_watchdog_recent_timestamp_not_enough(self):
        now=datetime(2026,12,23,13,0,tzinfo=timezone.utc)
        with patch('src.price_quality.expected_session',return_value='2026-12-22'):
            self.assertTrue(needs_refresh({'updated_at_utc':now.isoformat(),'price_quality':{'ready':True,'expected_session':'2026-12-21'}},now))
            self.assertTrue(needs_refresh({'updated_at_utc':now.isoformat(),'price_quality':{'ready':False,'expected_session':'2026-12-22'}},now))
            self.assertTrue(needs_refresh({'updated_at_utc':now.isoformat(),'price_quality':{'ready':True,'expected_session':'2026-12-22'}},now))
            self.assertFalse(needs_refresh({'updated_at_utc':now.isoformat(),'price_quality':{'ready':True,'expected_session':'2026-12-22','quality_version':2,'continuity_checked':True}},now))

    def test_fresh_latest_cannot_hide_missing_session(self):
        rows=frame([('NVDA','2026-12-21',141),('NVDA','2026-12-23',140)])
        result=price_quality(rows, expected='2026-12-23', symbols=['NVDA'])
        self.assertFalse(result['ready'])
        self.assertEqual(result['by_symbol']['NVDA']['status'],'gap')
        self.assertEqual(result['by_symbol']['NVDA']['missing_sessions'],['2026-12-22'])

    def test_same_latest_retry_repairs_gap_without_splicing(self):
        old=frame([('NVDA','2026-12-21',141),('NVDA','2026-12-23',140)])
        recovered=frame([('NVDA','2026-12-21',141),('NVDA','2026-12-22',134),('NVDA','2026-12-23',140)])
        result,source=choose_histories(old,old,lambda s: recovered,'2026-12-23',symbols=['NVDA'])
        self.assertEqual(source['NVDA'],'individual_retry')
        self.assertTrue(price_quality(result,expected='2026-12-23',symbols=['NVDA'])['ready'])
        failed,source=choose_histories(old,old,lambda s: old,'2026-12-23',symbols=['NVDA'])
        self.assertEqual(source['NVDA'],'primary_gap_after_retry')
        self.assertFalse(price_quality(failed,expected='2026-12-23',symbols=['NVDA'])['ready'])

    def test_weekend_holiday_are_not_gaps(self):
        rows=frame([('NVDA','2026-12-24',141),('NVDA','2026-12-28',140)])
        result=price_quality(rows,expected='2026-12-28',symbols=['NVDA'])
        self.assertTrue(result['ready'])
        self.assertEqual(result['by_symbol']['NVDA']['missing_sessions'],[])

    def test_calendar_holiday_and_early_close(self):
        try: import exchange_calendars
        except ImportError: self.skipTest('calendar dependency unavailable locally')
        self.assertEqual(expected_session('2026-12-25T20:00:00Z'),'2026-12-24')
        self.assertEqual(expected_session('2026-12-24T17:00:00Z'),'2026-12-23')
        self.assertEqual(expected_session('2026-12-24T19:05:00Z'),'2026-12-24')
        self.assertEqual(expected_session('2026-12-23T13:00:00Z'),'2026-12-22')

    def test_macro_uses_own_publication_window(self):
        macro=pd.DataFrame({'series':['CPIAUCSL','DGS10'],'date':['2026-11-01','2026-12-01'],'value':[3.7,5.]})
        q=macro_quality(macro,now='2026-12-23T13:00:00Z')
        self.assertEqual(q['CPIAUCSL']['status'],'within_publication_window')
        self.assertEqual(q['DGS10']['status'],'stale')
        self.assertEqual(q['DGS3MO']['status'],'missing')
