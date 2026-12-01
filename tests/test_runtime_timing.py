from datetime import datetime
import json
import logging
from runtime_timing import record_forecast, record_notification


def records(caplog):
    rows = [json.loads(r.message.split('RAIN_TIMING ',1)[1])
            for r in caplog.records if r.name == 'rain_timing']
    return [r for r in rows if r['event'] in ('forecast_ready','notification_outcome')]


def test_forecast_timing_keeps_negative_lead_and_converts_singapore_time(caplog):
    with caplog.at_level(logging.INFO):
        record_forecast(datetime(2026,11,15,12), datetime(2026,11,15,12,5),
                        2.5, 1.5, datetime(2026,11,15,12,5,10))
    row = records(caplog)[0]
    assert row['nominal_lead_seconds'] == -10
    assert row['observation_age_seconds'] == 310
    assert row['at'] == '2026-11-15T04:05:10+00:00'
    assert row['input_seconds'] == 1.5


def test_uncertain_send_is_not_telegram_acceptance_and_private_fields_absent(caplog):
    item = dict(id=12, userid=987, latitude=1.3, message='private', reason='start',
                observed_at=datetime(2026,11,15,12), forecast_at=datetime(2026,11,15,12,5))
    with caplog.at_level(logging.INFO):
        record_notification([item], 'uncertain', datetime(2026,11,15,12,1))
        record_notification([item], 'sent', datetime(2026,11,15,12,2))
    uncertain, accepted = records(caplog)
    assert not uncertain['telegram_accepted'] and accepted['telegram_accepted']
    assert accepted['nominal_lead_seconds'] == 180
    assert not {'userid','latitude','message'}.intersection(accepted)


def test_logging_failure_never_changes_successful_delivery(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError('log unavailable')
    monkeypatch.setattr(logging.getLogger('rain_timing'), 'info', fail)
    record_forecast(datetime(2026,11,15,12), datetime(2026,11,15,12,5), 1, .5)
    record_notification([dict(id=1, reason='start', observed_at=datetime(2026,11,15,12),
                             forecast_at=datetime(2026,11,15,12,5))], 'sent')
