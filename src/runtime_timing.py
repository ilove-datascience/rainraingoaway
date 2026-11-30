"""Small structured timing records in the existing bounded application log.

No recipients, coordinates, message contents or credentials. Telegram acceptance
is not proof that a user received/read a notice. Logging must not affect delivery.
"""
from datetime import datetime, timedelta, timezone
import json
import logging

SG = timezone(timedelta(hours=8))


def utc(value):
    # Existing bot forecast/database timestamps are naive Singapore local time.
    if value.tzinfo is None:
        value = value.replace(tzinfo=SG)
    return value.astimezone(timezone.utc)


def emit(fields):
    try:
        logging.getLogger('rain_timing').info('RAIN_TIMING %s', json.dumps(fields, allow_nan=False))
    except Exception:
        # Optional diagnostics must never turn a successful send into a retry.
        pass


def record_forecast(observed_at, valid_at, total_seconds, input_seconds, recorded_at=None):
    try:
        now = utc(recorded_at or datetime.now(timezone.utc))
        observed, valid = utc(observed_at), utc(valid_at)
        emit(dict(schema=1, event='forecast_ready', at=now.isoformat(),
                  observed_at=observed.isoformat(), valid_at=valid.isoformat(),
                  total_seconds=float(total_seconds), input_seconds=float(input_seconds),
                  nominal_lead_seconds=(valid-now).total_seconds(),
                  observation_age_seconds=(now-observed).total_seconds()))
    except Exception:
        pass


def record_notification(items, outcome, recorded_at=None):
    try:
        now = utc(recorded_at or datetime.now(timezone.utc))
        for item in items:
            observed, valid = utc(item['observed_at']), utc(item['forecast_at'])
            emit(dict(schema=1, event='notification_outcome', at=now.isoformat(),
                      outbox_id=int(item['id']), outcome=outcome,
                      reason=str(item['reason']), observed_at=observed.isoformat(),
                      valid_at=valid.isoformat(), nominal_lead_seconds=(valid-now).total_seconds(),
                      telegram_accepted=outcome == 'sent'))
    except Exception:
        pass
