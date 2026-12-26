"""Small structured timing records in the existing bounded application log.

No recipients, coordinates, message contents or credentials. Telegram acceptance
is not proof that a user received/read a notice. Logging must not affect delivery.
"""
from datetime import datetime, timedelta, timezone
import json
import logging
import atexit
import contextvars
from contextlib import contextmanager
import hashlib
import itertools
from pathlib import Path
import threading
import time
import uuid

SG = timezone(timedelta(hours=8))
_session = uuid.uuid4().hex
_sequence = itertools.count()
_ids = itertools.count(1)
_lock = threading.RLock()
_started = False
_attempt = contextvars.ContextVar('rain_timing_attempt', default=None)
_weather = contextvars.ContextVar('rain_timing_weather', default=None)
_frames = contextvars.ContextVar('verification_frames', default=None)


@contextmanager
def capture_frames():
    """Keep the frames actually consumed by one inference, including cache hits."""
    frames = []
    token = _frames.set(frames)
    try:
        yield frames
    finally:
        _frames.reset(token)


def safe(fn):
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            return None
    return wrapped


def utc(value):
    # Existing bot forecast/database timestamps are naive Singapore local time.
    if value.tzinfo is None:
        value = value.replace(tzinfo=SG)
    return value.astimezone(timezone.utc)


def emit(fields):
    global _started
    try:
        with _lock:
            def write(values):
                row = dict(values, schema=2, session=_session, seq=next(_sequence), monotonic_seconds=time.monotonic())
                row.setdefault('at', datetime.now(timezone.utc).isoformat())
                row.setdefault('attempt_id', _attempt.get())
                logging.getLogger('rain_timing').info('RAIN_TIMING %s', json.dumps(row, allow_nan=False))
            if not _started:
                _started = True
                write(dict(event='session_start'))
            write(fields)
    except Exception:
        # Optional diagnostics must never turn a successful send into a retry.
        pass


@safe
def event(name, **fields):
    emit(dict(event=name, **fields))


@safe
def new_id(kind):
    with _lock:
        return f'{kind}:{next(_ids)}'


@contextmanager
def attempt(tick):
    identity = new_id('forecast')
    token = _attempt.set(identity)
    event('attempt_started', tick=int(tick))
    try:
        yield
    except BaseException:
        event('attempt_finished', tick=int(tick), outcome='interrupted')
        raise
    finally:
        _attempt.reset(token)


@safe
def finish(tick, outcome):
    event('attempt_finished', tick=int(tick), outcome=outcome)
    import bot_verification as verification
    verification.submit('input_attempt', str(tick), verification.stamp(verification.now()), outcome)


@safe
def observation_bounds(times):
    values = [utc(t.to_pydatetime()).isoformat() for t in times if not __import__('pandas').isna(t)]
    return dict(earliest=min(values) if values else None,
                latest=max(values) if values else None, rows=len(values)) if values else None


@safe
def weather_selected(path, times):
    bounds = observation_bounds(times)
    _weather.set(dict(path=str(Path(path).resolve()), **bounds) if bounds else None)


@safe
def weather_metadata(path):
    value = _weather.get()
    if value and value['path'] == str(Path(path).resolve()):
        return {k:v for k,v in value.items() if k != 'path'}


@safe
def frame_selected(kind, metadata=None, tick=None):
    frames = _frames.get()
    if _attempt.get() is None and frames is None:
        return
    meta = metadata or {}
    source = meta.get('sources', {})
    # File identity only; no full local paths or weather station/coordinate rows.
    details = dict(path_kind=kind, tick=tick,
          sources={k:dict(sha256=v.get('sha256'),name=Path(v['path']).name) for k,v in source.items()},
          decoder=meta.get('decoder_version'),cleaning=meta.get('radar_cleaning_version'),
          cache_version=meta.get('cache_version'),array_sha256=meta.get('array_sha256'),
          weather_bounds_origin=meta.get('weather_bounds_origin'),
          weather=meta.get('weather_observation_bounds'), provenance_known=bool(source))
    if frames is not None:
        frames.append(details)
    if _attempt.get() is not None:
        event('frame_selected', **details)


@safe
def checkpoint_snapshot(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''): h.update(chunk)
    return h.hexdigest()


@safe
def checkpoint_loaded(model, path, before):
    after=checkpoint_snapshot(path)
    model._rain_timing_checkpoint = dict(sha256=after if before and before==after else None,
                                         name=Path(path).name, stable=bool(before and before==after))


@safe
def worker_started(model):
    value = getattr(model, '_rain_timing_checkpoint', None)
    event('worker_started', checkpoint=value if isinstance(value,dict) else None)


@safe
def outbox_event(name, item, **extra):
    event(name,outbox_id=int(item['id']), reason=str(item['reason']),
          observed_at=utc(item['observed_at']).isoformat(),valid_at=utc(item['forecast_at']).isoformat(),**extra)


def _shutdown():
    if _started: event('session_end')


atexit.register(_shutdown)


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


def record_notification(items, outcome, recorded_at=None, batch_id=None, outcome_reason=None):
    try:
        now = utc(recorded_at or datetime.now(timezone.utc))
        for item in items:
            observed, valid = utc(item['observed_at']), utc(item['forecast_at'])
            emit(dict(schema=1, event='notification_outcome', at=now.isoformat(),
                      outbox_id=int(item['id']), outcome=outcome,
                      reason=str(item['reason']), observed_at=observed.isoformat(),
                      valid_at=valid.isoformat(), nominal_lead_seconds=(valid-now).total_seconds(),
                      telegram_accepted=outcome == 'sent',batch_id=batch_id,outcome_reason=outcome_reason))
    except Exception:
        pass
