# Local warning timing instrumentation

Prepared while remote deployment is on hold. This branch adds diagnostics only; it does not change the model, freshness rules, notification decisions or retry behavior.

The existing bounded application log receives `RAIN_TIMING` JSON records:

- `forecast_ready`: UTC completion time, observation/valid times, monotonic total and input-build duration, observation age and signed lead remaining. Negative lead is retained. The total includes preprocessing, inference and postprocessing; it is not GPU kernel time. Only successful builds are recorded, so this is not a forecast-availability denominator.
- `notification_outcome`: internal outbox ID, reason, UTC outcome time, observed/valid times, signed nominal lead and whether Telegram accepted the request. `sent` means an API receipt, not device delivery or user reading. Uncertain, failed and requeued outcomes are explicitly not acceptance. Receipt-only database retries do not create another send record.

These records omit recipient IDs, coordinates, message contents and credentials. Logging failures are isolated from forecasting/delivery. Existing naive bot/database datetimes are interpreted as Singapore time and written in UTC.

Validated locally with 47 tests across timing helpers, model worker, model queue, fallback and notification delivery. Tests use mocked Telegram/database operations; no messages were sent. Forecast output and notification decisions are unchanged.

Current limitations: no deployed records yet; no upstream first-availability proof; selected weather-row ages are not captured by these two hooks; no automatic inference from an actual-radar notice to forecast lead. Future analysis must distinguish forecast notices from observed-rain notices, deduplicate accepted outbox IDs, and retain late/uncertain/missing cases. Collector/source identity events and actual source selections must accompany any end-to-end latency claim. No deployment or push is part of this work.
