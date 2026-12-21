"""Wake the normal PTB jobs without bypassing the queue or durable outbox."""
import asyncio
import logging

logger = logging.getLogger(__name__)


class AlertWakeups:
    def __init__(self, frames, process, deliver):
        self.frames = frames
        self.process = process
        self.deliver = deliver
        self.lock = asyncio.Lock()
        self.scheduled = False

    async def start(self, app):
        loop = asyncio.get_running_loop()
        self.jobs = app.job_queue
        self.frames.wake = lambda: loop.call_soon_threadsafe(self.schedule_model)
        if not self.frames.empty():
            self.schedule_model()

    async def stop(self, app):
        self.frames.wake = None

    def schedule_model(self):
        if not self.scheduled and not self.frames.empty():
            try:
                self.jobs.run_once(self.on_frame, when=0.05, name='model-ready')
                self.scheduled = True
            except Exception:
                logger.exception('Model wakeup unavailable, retaining periodic check')

    async def on_frame(self, context):
        try:
            async with self.lock:
                if not self.frames.empty():
                    await self.process(context)
        finally:
            self.scheduled = False
        # On failure, leave retries to the fallback poll or a new arrival.
        self.schedule_model()

    async def poll(self, context):
        # Retry failed or incomplete work even if no new frame arrived.
        async with self.lock:
            if self.scheduled and not self.jobs.get_jobs_by_name('model-ready'):
                self.scheduled = False
            await self.process(context)

    def after_commit(self, wait):
        try:
            self.jobs.run_once(self.deliver, when=max(0, wait)+0.1, name='rain-outbox-ready')
        except Exception:
            logger.exception('Outbox wakeup unavailable, retaining periodic delivery')
