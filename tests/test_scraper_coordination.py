"""Offline regression tests; no API credentials or model runtime required."""
import ast
from datetime import datetime, timedelta
import importlib.util
from pathlib import Path
import queue
import tempfile
import types
import unittest
from unittest.mock import Mock
import uuid

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('frame_cache', ROOT / 'src/scraping/frame_cache.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def radar_functions(data_dir):
    # Isolate HTTP/filesystem functions from unrelated optional runtime imports.
    source = ast.parse((ROOT / 'src/scraping/rain_areas.py').read_text())
    funcs = [node for node in source.body if isinstance(node, ast.FunctionDef)
             and node.name in {'fetch_radar_snapshot', 'scrape_once'}]
    requests = types.SimpleNamespace(
        get=Mock(), exceptions=types.SimpleNamespace(Timeout=TimeoutError, HTTPError=RuntimeError))
    env = dict(DATA_DIR=Path(data_dir), Path=Path, datetime=datetime, timedelta=timedelta,
               requests=requests, time=types.SimpleNamespace(sleep=Mock()), uuid=uuid,
               SG_OFFSET_HOURS=8, datetime_now_str=Mock(return_value=202609101200))
    exec(compile(ast.Module(body=funcs, type_ignores=[]), 'radar-functions', 'exec'), env)
    return env, requests


class ScraperTests(unittest.TestCase):
    def test_240km_download_uses_archive_endpoint_and_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            env, requests = radar_functions(directory)
            requests.get.return_value = types.SimpleNamespace(status_code=200, raise_for_status=Mock(), content=b'radar240')
            _, path, fallback = env['fetch_radar_snapshot']('240km', 202609101200)
            self.assertEqual(path, Path(directory) / '240km/png/202609101200.png')
            self.assertEqual(path.read_bytes(), b'radar240')
            self.assertIn('/240km/dpsri_240km_', requests.get.call_args.args[0])
            self.assertFalse(fallback)

    def test_240km_does_not_enqueue_model_frames(self):
        env, _ = radar_functions('.')
        env['fetch_radar_snapshot'] = Mock(return_value=(202609101200, None, False))
        ready = queue.Queue()
        self.assertFalse(env['scrape_once'](('240km',), ready))
        self.assertTrue(ready.empty())

    def test_startup_uses_independent_radar_workers(self):
        tree = ast.parse((ROOT / 'src/main.py').read_text(encoding='utf-8'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        thread = Mock()
        scrape = Mock()
        env = dict(datetime_now_str=lambda **kw: 202609101200, SG_OFFSET_HOURS=8,
                   queue=queue, ModelReadyQueue=queue.Queue, threading=types.SimpleNamespace(Thread=thread),
                   run_frame_cache_worker=Mock(), run_scraper_forever=scrape,
                   run_weather_scraper_forever=Mock(), run_rainfall_scraper_forever=Mock(), ensure_normalization_stats=Mock(),
                   load_model=Mock(), check_history=Mock(return_value=True), run_bot=Mock(), DATA_PATH='70km')
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'startup', 'exec'), env)
        env['main']()
        radars = [c.kwargs for c in thread.call_args_list if c.kwargs['target'] is scrape]
        self.assertEqual([c['kwargs']['img_names'] for c in radars], [('70km',), ('240km',)])
        self.assertTrue(all(c['daemon'] for c in radars))

    def test_cached_current_makes_no_request(self):
        with tempfile.TemporaryDirectory() as directory:
            env, requests = radar_functions(directory)
            path = Path(directory) / '70km/png/202609101200.png'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'existing')
            self.assertEqual(env['fetch_radar_snapshot']('70km', 202609101200), (202609101200, path, False))
            requests.get.assert_not_called()

    def test_missing_current_reuses_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            env, requests = radar_functions(directory)
            path = Path(directory) / '70km/png/202609101155.png'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'existing')
            requests.get.return_value = types.SimpleNamespace(status_code=404, raise_for_status=Mock(side_effect=RuntimeError('404')))
            self.assertEqual(env['fetch_radar_snapshot']('70km', 202609101200), (202609101155, path, True))
            self.assertEqual(requests.get.call_count, 1)
            self.assertEqual(path.read_bytes(), b'existing')

    def test_download_published_without_temp_files(self):
        with tempfile.TemporaryDirectory() as directory:
            env, requests = radar_functions(directory)
            requests.get.return_value = types.SimpleNamespace(status_code=200, raise_for_status=Mock(), content=b'new')
            _, path, fallback = env['fetch_radar_snapshot']('70km', 202609101200)
            self.assertFalse(fallback)
            self.assertEqual(path.read_bytes(), b'new')
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failure_keeps_fast_retry(self):
        env, _ = radar_functions('.')
        env['fetch_radar_snapshot'] = Mock(side_effect=RuntimeError('network'))
        self.assertTrue(env['scrape_once'](('70km',)))

    def test_exact_gap_fetch_does_not_accept_older_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            env, requests = radar_functions(directory)
            path = Path(directory) / '70km/png/202609101155.png'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'existing')
            requests.get.return_value = types.SimpleNamespace(status_code=404, raise_for_status=Mock(side_effect=RuntimeError('404')))
            with self.assertRaises(RuntimeError):
                env['fetch_radar_snapshot']('70km', 202609101200, allow_fallback=False)
            self.assertEqual(requests.get.call_count, 1)

    def test_recent_gaps_recovered_and_announced(self):
        with tempfile.TemporaryDirectory() as directory:
            env, _ = radar_functions(directory)
            fetch = Mock(side_effect=[(202609101200,None,False), (202609101155,None,False), (202609101150,None,False)])
            env['fetch_radar_snapshot'] = fetch
            ready = queue.Queue()
            self.assertFalse(env['scrape_once'](('70km',), ready))
            self.assertEqual([ready.get_nowait() for _ in range(3)], [202609101200,202609101155,202609101150])
            self.assertEqual(fetch.call_args_list[1].kwargs, {'allow_fallback':False})

    def test_unavailable_gap_keeps_fast_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            env, _ = radar_functions(directory)
            env['fetch_radar_snapshot'] = Mock(side_effect=[(202609101200,None,False), RuntimeError('404'), RuntimeError('404')])
            self.assertTrue(env['scrape_once'](('70km',)))

    def test_success_crossing_boundary_requests_fast_retry(self):
        env, _ = radar_functions('.')
        # Request starts before 14:05, completes after it with the 14:00 image.
        env['fetch_radar_snapshot'] = Mock(return_value=(202609221400, None, False))
        env['datetime_now_str'].return_value = 202609221405
        self.assertTrue(env['scrape_once'](('240km',)))

    def test_history_repair_crossing_midnight_requests_fast_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            env, _ = radar_functions(directory)
            env['datetime_now_str'].return_value = 202609222355
            def fetch(name, tick=None, **kwargs):
                if tick is None:
                    return 202609222355, None, False
                env['datetime_now_str'].return_value = 202609230000
                return tick, None, False
            env['fetch_radar_snapshot'] = Mock(side_effect=fetch)
            self.assertTrue(env['scrape_once'](('70km',)))

    def test_loop_recovers_from_boundary_lag_without_five_minute_sleep(self):
        env, _ = radar_functions('.')
        tree = ast.parse((ROOT/'src/scraping/rain_areas.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {'run_scraper_forever', 'fallback_sleep_seconds'}]
        env.update(FETCH_INTERVAL_SECONDS=300, queue=queue,
                   sleep_until_next_five_minute_boundary=Mock(side_effect=StopIteration))
        env['datetime_now_str'].return_value = 202609221405
        env['fetch_radar_snapshot'] = Mock(side_effect=[
            (202609221400,None,False), (202609221405,None,False)])
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'scraper-loop','exec'),env)
        with self.assertRaises(StopIteration):
            env['run_scraper_forever'](('240km',), file_ready_queue=queue.Queue())
        self.assertEqual(env['fetch_radar_snapshot'].call_count, 2)
        env['time'].sleep.assert_called_once_with(15.0)
        env['sleep_until_next_five_minute_boundary'].assert_called_once()

    def test_either_arrival_order_builds_once(self):
        for order in [('radar', 'weather'), ('weather', 'radar')]:
            with self.subTest(order=order):
                available = set()
                events = iter([*order, 'radar', None])
                tick = 202609101200
                def get():
                    event = next(events)
                    if event is None:
                        return None
                    available.add(event)
                    return tick
                build = Mock(side_effect=lambda *a, **kw: object() if len(available) == 2 else None)
                ready = queue.Queue()
                worker.run_frame_cache_worker(types.SimpleNamespace(get=get), ready, build)
                self.assertEqual(build.call_count, 2)
                self.assertEqual(ready.get_nowait(), tick)
                self.assertTrue(ready.empty())


if __name__ == '__main__':
    unittest.main()
