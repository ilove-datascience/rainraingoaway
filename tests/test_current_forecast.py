"""On-demand bulletin refresh, date semantics and failure handling."""
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
import requests
from telegram_code import weather_schedule as module
from telegram_code.daily_forecast import SGT


class CurrentForecastTests(IsolatedAsyncioTestCase):
    async def test_fresh_bulletin_matches_schedule_format_and_preserves_keyboard(self):
        # Even at 22:00 Current forecast describes today, not tomorrow's bulletin.
        now = datetime(2026, 11, 29, 22, tzinfo=SGT)
        forecast = dict(outlook='Showers', low=25, high=32,
            issued_at=now-timedelta(hours=1), valid_from=now-timedelta(hours=4),
            valid_until=now+timedelta(hours=20))
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=42),
            effective_message=SimpleNamespace(reply_text=AsyncMock()))
        context = SimpleNamespace(application=SimpleNamespace(bot_data={'scheduled_forecast_cache': {'old': True}}))
        hourly = 'Around Main\nHourly chance up to 70%.'
        with patch.object(module, '_sg_time', side_effect=lambda value=None: value or now), \
                patch.object(module, 'fetch_daily_forecast', return_value=forecast) as fetch, \
                patch.object(module, 'hourly_forecast_text', AsyncMock(return_value=hourly)) as hourly_fetch:
            await module.current_forecast_command(update, context)
            await module.current_forecast_command(update, context)
        self.assertEqual(fetch.call_count, 2)
        hourly_fetch.assert_awaited_with(context.application.bot_data, 42, now.date(), now, refresh=True)
        call = update.effective_message.reply_text.await_args
        self.assertEqual(call.args[0], module.format_bulletin(forecast, 'current', now, hourly=hourly))
        self.assertNotIn('reply_markup', call.kwargs)
        self.assertIn('Current forecast · Sun 29 Nov', call.args[0])
        self.assertIn('70%', call.args[0])

    async def test_missing_or_failed_source_never_sends_cached_bulletin(self):
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=42),
            effective_message=SimpleNamespace(reply_text=AsyncMock()))
        context = SimpleNamespace(application=SimpleNamespace(bot_data={}))
        for value in (None, requests.Timeout()):
            with patch.object(module, 'fetch_daily_forecast', side_effect=value if isinstance(value, Exception) else None,
                              return_value=None), \
                    patch.object(module, 'hourly_forecast_text', AsyncMock()) as hourly:
                await module.current_forecast_command(update, context)
                self.assertIn('unavailable', update.effective_message.reply_text.await_args.args[0])
                hourly.assert_not_awaited()

    async def test_optional_hourly_failure_is_explicit(self):
        now = datetime(2026, 11, 29, 12, tzinfo=SGT)
        forecast = dict(outlook='Showers', low=25, high=32, issued_at=now,
                        valid_from=now, valid_until=now+timedelta(hours=12))
        update = SimpleNamespace(effective_chat=SimpleNamespace(id=42),
            effective_message=SimpleNamespace(reply_text=AsyncMock()))
        context = SimpleNamespace(application=SimpleNamespace(bot_data={}))
        with patch.object(module, '_sg_time', side_effect=lambda value=None: value or now), \
                patch.object(module, 'fetch_daily_forecast', return_value=forecast), \
                patch.object(module, 'hourly_forecast_text', AsyncMock(side_effect=OSError())):
            await module.current_forecast_command(update, context)
        text = update.effective_message.reply_text.await_args.args[0]
        self.assertIn('Showers', text)
        self.assertIn('Hourly rain percentages are unavailable', text)
