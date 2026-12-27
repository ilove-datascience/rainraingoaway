import json
import queue
import sqlite3
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import bot_verification as v
from verification_report import summary
from telegram_code import feedback


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.executescript(v.SCHEMA)
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.start = datetime(2026, 12, 25, 23, 55)
        self.row = dict(latitude=1.31, longitude=103.8, mode='automatic', alerts_enabled=True)
        self.grid = np.zeros((120,217))
        p = patch.multiple(v, _enabled=True, _events=queue.Queue(10))
        p.start()
        self.addCleanup(p.stop)

    def drain(self):
        while not v._events.empty():
            v.save(self.db,*v._events.get_nowait())

    def point(self, minutes, observed, forecast=None):
        t = self.start + timedelta(minutes=minutes)
        v.record_point(self.row, dict(observed_at=t,next_tick=t+timedelta(minutes=5),
                       generated_at=t+timedelta(minutes=1),actual_radar=self.grid),
                       observed, forecast, 300)
        self.drain()

    def report(self, fb=None):
        return summary(self.db, fb, self.start+timedelta(hours=1))

    def test_radar_first_no_overwrite_and_no_dry_imputation(self):
        self.point(0,0)
        self.point(0,0,.003)
        self.point(0,0,0)
        self.assertEqual(self.report()['radar'], {'unknown':1})
        self.point(5,0,0)
        self.point(10,.2)
        result = self.report()
        self.assertEqual(result['radar'],{'false_alarm':1,'miss':1})
        self.assertEqual(result['wet_predictions_radar_timing'],{'wet_next_tick':1})
        self.assertEqual(result['gauge_within_5km'],{'unknown':2})
        self.assertEqual(result['forecasts']['radar_wet_only_off_center'],1)
        self.assertEqual(result['reported_same_cell'],{'unknown':2})

    def test_midnight_gauge_join_and_missing_reading(self):
        self.point(0,0,.5)
        self.point(5,0,0)
        folder = Path(self.folder.name)
        day = self.start.date()+timedelta(days=2)
        v.reconcile(self.db,folder,day)
        self.assertEqual(self.report()['gauge_within_5km'],{'unknown':2})
        data = dict(readingUnit='mm',readingType='TB1 Rainfall 5 Minute Total F',
                    stations=[dict(id='A',name='Near',location=dict(latitude=1.31,longitude=103.8))],
                    readings=[dict(timestamp='2026-12-25T16:00:00+00:00',
                                   data=[dict(stationId='A',value=.2)])])
        (folder/'rainfall_20261226.json').write_text(json.dumps(dict(pages=[dict(code=0,data=data)])))
        v.reconcile(self.db,folder,day)
        v.reconcile(self.db,folder,day)
        self.assertEqual(self.report()['gauge_within_5km'],{'hit':1,'unknown':1})
        self.db.execute('UPDATE gauges SET km=6')
        self.assertEqual(self.report()['gauge_within_5km'],{'unknown':2})

    def test_inactive_and_overflow(self):
        self.row['alerts_enabled'] = False
        self.point(0,0,0)
        self.assertFalse(self.report()['forecasts'])
        with patch.object(v,'_events',queue.Queue(1)):
            v.submit('attempt','t','early')
            with self.assertLogs(v.LOG,level='WARNING'):
                v.submit('attempt','t','expired')

    def test_batch_and_conflicting_reports(self):
        self.point(0,0,.2)
        fb = sqlite3.connect(':memory:')
        self.addCleanup(fb.close)
        fb.executescript('CREATE TABLE feedback_snapshots(token,latitude,longitude,target_at,kind);'
                         'CREATE TABLE feedback_reports(token,raining);')
        fb.execute("INSERT INTO feedback_snapshots VALUES('abc',1.31,103.8,'2026-12-25T16:00:00+00:00','forecast')")
        fb.executemany("INSERT INTO feedback_reports VALUES('abc',?)", [(1,),(0,)])
        buttons = [SimpleNamespace(callback_data='rainfb:abc:'+x) for x in ['dry','wet']]
        v.record_delivery(SimpleNamespace(inline_keyboard=[buttons]),self.start,1)
        v.record_delivery(None,self.start,2)
        self.drain()
        r=self.report(fb)
        self.assertEqual(r['offer_window']['answered'],1)
        self.assertEqual(r['offer_window']['one_minute_or_more'],1)
        self.assertEqual(r['reported_same_cell'],{'conflict':1})
        self.assertEqual(r['forecast_offer_votes'],{'conflict':1})
        self.assertEqual(r['linked_forecast_offers'],1)
        self.assertEqual(r['forecast_offer_observations']['mm'],{'unknown':1})
        self.assertEqual((r['sent_messages'],r['sent_items'],r['offered_locations']),(2,3,1))

    def test_current_feedback_counts_as_answer_without_labelling_target(self):
        self.point(0,0,.2)
        with patch.object(feedback,'DB_PATH',Path(self.folder.name)/'f.db'):
            target = self.start + timedelta(minutes=5)
            sent = feedback._time(self.start)
            row = feedback._snapshot(dict(kind='forecast',latitude=1.31,longitude=103.8,label='A',
                observed_at=self.start,target_at=target),sent)
            token,_ = feedback._store_snapshots(1,[row],sent)[0]
            v.record_delivery(SimpleNamespace(inline_keyboard=[[SimpleNamespace(
                callback_data=f'rainfb:{token}:wet')]]), self.start, 1)
            with self.assertRaises(feedback.FeedbackRejected):
                feedback._record_report(token,1,1,1,1,sent+timedelta(hours=1),sent,'a')
            feedback._record_report(token,1,1,1,1,sent+timedelta(minutes=40),sent,'b')
            self.drain()
            fb = feedback._connect()
            self.addCleanup(fb.close)
            report = self.report(fb)
            self.assertEqual(report['attempts'],{'expired':1,'saved':1})
            self.assertEqual(report['current_reports'],{'raining':1})
            self.assertEqual(report['offer_window']['answered'],1)
            self.assertEqual(report['forecast_offers'],1)
            self.assertEqual(report['forecast_offer_votes'],{})
            self.assertEqual(report['reported_same_cell'],{'unknown':1})
