"""Weather retries preserve the requested timestamp and do not lose gaps."""
import ast
from pathlib import Path
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
import tempfile
import queue
import unittest
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from scraping.gov_api import usable_weather

class WeatherRetryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(__file__).resolve().parents[1] / 'src/scraping/gov_api.py'
        nodes = [n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.FunctionDef) and n.name in ('collect_pending_weather', 'main')]
        self.frame = pd.DataFrame([dict(timestamp='2026-09-18T11:00:00+08:00',
            longitude=103.8,latitude=1.3,humidity=80,temperature=28,wind_dir=30,wind_speed=2)])
        class Clock:
            @staticmethod
            def now(tz): return datetime(2026,9,18,12,20)
        self.env = dict(datetime=Clock, SINGAPORE_TZ=None, WEATHER_RETRY_MAX_AGE=timedelta(hours=1),
                        OUTPUT_DIR=Path(self.tmp.name), fetch_once=Mock(return_value=self.frame),
                        save_to_csv=Mock(), usable_weather=usable_weather, pd=pd, timedelta=timedelta)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'weather','exec'),self.env)

    def test_failed_timestamp_retried_and_announced_only_after_save(self):
        tick = datetime(2026,9,18,12)
        pending = {tick}
        ready = queue.Queue()
        frame = self.env['fetch_once'].return_value
        self.env['fetch_once'].side_effect = [RuntimeError('429'),frame]
        self.env['collect_pending_weather'](pending,ready)
        self.assertEqual(pending,{tick})
        self.assertTrue(ready.empty())
        self.env['collect_pending_weather'](pending,ready)
        self.assertFalse(pending)
        self.assertEqual(ready.get_nowait(),202609181200)
        self.assertEqual([c.args[0] for c in self.env['fetch_once'].call_args_list],[tick,tick])
        self.env['save_to_csv'].assert_called_once_with(frame,timestamp='202609181200')

    def test_newest_and_oldest_processed_without_losing_middle(self):
        ticks = [datetime(2026,9,18,12)+timedelta(minutes=5*i) for i in range(4)]
        pending = set(ticks)
        self.env['collect_pending_weather'](pending)
        self.assertEqual([c.args[0] for c in self.env['fetch_once'].call_args_list],[ticks[-1],ticks[0]])
        self.assertEqual(pending,set(ticks[1:3]))

    def test_retries_expire_at_one_hour(self):
        expired = datetime(2026,9,18,11,20)
        fresh = datetime(2026,9,18,12,15)
        pending = {expired,fresh}
        self.env['collect_pending_weather'](pending)
        self.assertFalse(pending)
        self.env['fetch_once'].assert_called_once_with(fresh)

    def test_slow_request_does_not_start_expired_older_retry(self):
        ticks = [datetime(2026,9,18,11,30),datetime(2026,9,18,12,20)]
        self.env['datetime'] = SimpleNamespace(now=Mock(side_effect=[
            datetime(2026,9,18,12,20), datetime(2026,9,18,12,20), datetime(2026,9,18,12,31)]))
        pending = set(ticks)
        self.env['collect_pending_weather'](pending)
        self.env['fetch_once'].assert_called_once_with(ticks[-1])
        self.assertFalse(pending)

    def test_slow_loop_queues_every_elapsed_five_minute_tick(self):
        self.env['timedelta'] = timedelta
        self.env['datetime'] = SimpleNamespace(now=Mock(side_effect=[
            datetime(2026,9,18,12), datetime(2026,9,18,12), datetime(2026,9,18,12,12)]))
        captured = []
        def collect(pending, ready, retries):
            captured.append(sorted(pending))
            pending.clear()
        self.env['collect_pending_weather'] = collect
        self.env['time'] = SimpleNamespace(sleep=Mock(side_effect=[None,KeyboardInterrupt]))
        with self.assertRaises(KeyboardInterrupt):
            self.env['main']()
        self.assertEqual(captured[1], [datetime(2026,9,18,12,5),datetime(2026,9,18,12,10)])

    def test_existing_file_is_not_refetched(self):
        self.frame.to_csv(Path(self.tmp.name)/'weather_202609181200.csv',index=False)
        pending = {datetime(2026,9,18,12)}
        self.env['collect_pending_weather'](pending)
        self.assertFalse(pending)
        self.env['fetch_once'].assert_not_called()

    def test_empty_response_remains_pending(self):
        self.env['fetch_once'].return_value = pd.DataFrame()
        pending = {datetime(2026,9,18,12)}
        self.env['collect_pending_weather'](pending)
        self.assertTrue(pending)
        self.env['save_to_csv'].assert_not_called()

    def test_incomplete_file_retried_at_original_time_and_repaired(self):
        tick = datetime(2026,9,18,12)
        pending, retries, ready = {tick}, {}, queue.Queue()
        incomplete = self.frame.drop(columns='temperature')
        incomplete.to_csv(Path(self.tmp.name)/'weather_202609181200.csv',index=False)
        self.env['fetch_once'].side_effect = [incomplete, self.frame]
        collect = self.env['collect_pending_weather']
        collect(pending,ready,tick,retries)
        collect(pending,ready,tick+timedelta(seconds=30),retries)
        self.assertTrue(ready.empty())
        self.env['save_to_csv'].assert_not_called()
        collect(pending,ready,tick+timedelta(seconds=60),retries)
        self.assertEqual(ready.get_nowait(),202609181200)
        self.assertEqual([call.args[0] for call in self.env['fetch_once'].call_args_list],[tick,tick])
        self.env['save_to_csv'].assert_called_once_with(self.frame,timestamp='202609181200')

    def test_incomplete_retries_stop_and_other_ticks_continue(self):
        tick = datetime(2026,9,18,12)
        pending, retries = {tick}, {}
        self.env['fetch_once'].return_value = self.frame.assign(temperature=float('inf'))
        for minute in (0,1,3,6,7):
            if minute==6:
                pending.add(tick+timedelta(minutes=5))
            self.env['collect_pending_weather'](pending,now=tick+timedelta(minutes=minute),retries=retries)
        self.assertNotIn(tick,pending)
        self.assertEqual(sum(c.args[0]==tick for c in self.env['fetch_once'].call_args_list),4)
        self.assertIn(tick+timedelta(minutes=5),pending)
        self.env['save_to_csv'].assert_not_called()

    def test_future_weather_not_accepted(self):
        self.assertFalse(usable_weather(self.frame,datetime(2026,9,18,10,55)))

if __name__ == '__main__': unittest.main()
