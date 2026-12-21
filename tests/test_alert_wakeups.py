import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from scraping.frame_cache import ModelReadyQueue
from telegram_code.alert_wakeups import AlertWakeups


class WakeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.jobs = Mock()
        self.app = SimpleNamespace(job_queue=self.jobs)
        self.frames = ModelReadyQueue()
        self.process = AsyncMock()
        self.wake = AlertWakeups(self.frames, self.process, AsyncMock())

    async def test_startup_burst_and_shutdown(self):
        self.frames.put(1)
        await self.wake.start(self.app)
        await asyncio.to_thread(self.frames.put, 2)
        self.jobs.run_once.assert_called_once()
        self.process.side_effect = lambda ctx: [self.frames.get_nowait() for _ in range(2)]
        await self.wake.on_frame(None)
        self.assertTrue(self.frames.empty())
        await self.wake.stop(self.app)
        self.frames.put(3)
        self.jobs.run_once.assert_called_once()

    async def test_poll_and_wakeup_do_not_double_process(self):
        await self.wake.start(self.app)
        self.frames.put(1)
        self.process.side_effect = lambda ctx: self.frames.get_nowait()
        await asyncio.gather(self.wake.poll(None), self.wake.on_frame(None))
        self.process.assert_awaited_once()

    async def test_arrival_during_processing_schedules_followup(self):
        self.frames.put(1)
        await self.wake.start(self.app)
        async def process(ctx):
            self.frames.get_nowait()
            await asyncio.to_thread(self.frames.put, 2)
        self.process.side_effect = process
        await self.wake.on_frame(None)
        self.assertEqual(self.jobs.run_once.call_count,2)

    async def test_scheduler_failure_preserves_poll_fallback(self):
        self.jobs.run_once.side_effect = RuntimeError('unavailable')
        self.frames.put(1)
        with self.assertLogs('telegram_code.alert_wakeups',level='ERROR'):
            await self.wake.start(self.app)
            self.wake.after_commit(15)
        self.assertFalse(self.wake.scheduled)
        await self.wake.poll(None)
        self.process.assert_awaited_once()

    async def test_dispatch_waits_for_group_deadline(self):
        await self.wake.start(self.app)
        self.wake.after_commit(14)
        self.jobs.run_once.assert_called_once_with(self.wake.deliver,when=14.1,name='rain-outbox-ready')

    async def test_failed_job_does_not_spin(self):
        self.frames.put(1)
        await self.wake.start(self.app)
        self.process.side_effect = RuntimeError('temporary failure')
        with self.assertRaises(RuntimeError):
            await self.wake.on_frame(None)
        self.jobs.run_once.assert_called_once()
        self.assertFalse(self.wake.scheduled)

    async def test_real_job_queue_without_polling_or_network(self):
        from telegram.ext import Application
        done = asyncio.Event()
        handled = []

        async def process(context):
            handled.append(self.frames.get_nowait())
            wake.after_commit(0)

        async def deliver(context):
            done.set()

        wake = AlertWakeups(self.frames, process, deliver)
        app = (Application.builder().token('1234:offline-test')
               .post_init(wake.start).post_shutdown(wake.stop).build())
        await app.post_init(app)
        await app.job_queue.start()
        try:
            await asyncio.to_thread(self.frames.put, 123)
            await asyncio.wait_for(done.wait(), timeout=3)
            self.assertEqual(handled, [123])
        finally:
            await app.job_queue.stop()
            await app.post_shutdown(app)
