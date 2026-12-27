"""Chat-bound, time-specific user reports; weather delivery never depends on this store."""
import asyncio
from datetime import datetime, timedelta, timezone
import logging
import math
from numbers import Integral, Real
from pathlib import Path
import re
import secrets
import sqlite3

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
import bot_verification as verification


logger = logging.getLogger(__name__)
DB_PATH = Path(__file__).resolve().parents[2] / 'data' / 'forecast_feedback.sqlite3'
SGT = timezone(timedelta(hours=8))
UTC = timezone.utc
REPORT_WINDOW = timedelta(hours=1)
LEGACY_WINDOW = timedelta(minutes=5)
FEEDBACK_PROMPT = 'Raining there now? Tap within 1 hour.\nWe record your reply time.'
TOKEN_PREFIX = 'now_'
CALLBACK_PATTERN = rf'^rainfb:{TOKEN_PREFIX}[A-Za-z0-9_-]{{16}}:(?:dry|wet)$'


class FeedbackQueue(asyncio.Queue):
    """Stamp incoming callbacks before slow handlers can delay them."""
    def __init__(self):
        super().__init__()
        self.receipts = {}

    def put_nowait(self, update):
        query = getattr(update, 'callback_query', None)
        data = getattr(query, 'data', None)
        if isinstance(data, str) and re.fullmatch(CALLBACK_PATTERN, data):
            self.receipts.setdefault(query.id, _utc_now())
            if len(self.receipts) > 4096:
                self.receipts.pop(next(iter(self.receipts)))
        super().put_nowait(update)


class FeedbackRejected(ValueError):
    """An expected rejection safe to show to the reporter."""


def _utc_now():
    return datetime.now(UTC)


def _integer(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f'Invalid {name}')
    value = int(value)
    if abs(value) > 2**63-1 or (minimum is not None and value < minimum):
        raise ValueError(f'Invalid {name}')
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'Invalid {name}')
    return float(value)


def _time(value):
    if not isinstance(value, datetime):
        raise ValueError('Snapshot times must be datetimes')
    # Existing radar filenames and database datetimes use Singapore local time.
    return (value.replace(tzinfo=SGT) if value.tzinfo is None else value).astimezone(UTC)


def _snapshot(value, now):
    if not isinstance(value, dict) or value.get('kind') not in ('forecast', 'radar'):
        raise ValueError('Invalid snapshot kind')
    latitude = _number(value.get('latitude'), 'latitude')
    longitude = _number(value.get('longitude'), 'longitude')
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError('Invalid snapshot coordinates')
    label = value.get('label')
    if not isinstance(label, str) or not label.strip() or len(label) > 80:
        raise ValueError('Invalid snapshot label')
    label = ' '.join(label.split())
    observed, target = _time(value.get('observed_at')), _time(value.get('target_at'))
    if observed > now or target < observed:
        raise ValueError('Invalid snapshot time order')
    if value['kind'] == 'radar' and target != observed:
        raise ValueError('Radar target must match its observation time')
    result = dict(kind=value['kind'], latitude=latitude, longitude=longitude,
                  label=label, observed_at=observed.isoformat(), target_at=target.isoformat())
    for key in ('location_id', 'settings_version'):
        result[key] = None if value.get(key) is None else _integer(value[key], key, minimum=0)
    for key in ('forecast_value', 'radar_value', 'radius_m'):
        result[key] = None if value.get(key) is None else _number(value[key], key)
    if result['radius_m'] is not None and result['radius_m'] < 0:
        raise ValueError('Invalid radius')
    source = value.get('source')
    if source is not None and (not isinstance(source, str) or len(source) > 512):
        raise ValueError('Invalid snapshot source')
    result['source'] = source
    # Presentation order can have gaps when a map includes an ineligible location.
    index = value.get('display_index')
    result['display_index'] = None if index is None else _integer(index, 'display index', minimum=1)
    if result['display_index'] is not None and result['display_index'] > 6:
        raise ValueError('Invalid display index')
    return result


def _connect():
    path = Path(DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=1)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys = ON')
        connection.executescript('''
            CREATE TABLE IF NOT EXISTS feedback_snapshots (
                token TEXT PRIMARY KEY, chat_id INTEGER NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('forecast','radar')),
                latitude REAL NOT NULL, longitude REAL NOT NULL, label TEXT NOT NULL,
                location_id INTEGER, settings_version INTEGER,
                observed_at TEXT NOT NULL, target_at TEXT NOT NULL,
                forecast_value REAL, radar_value REAL, radius_m REAL, source TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback_reports (
                token TEXT NOT NULL REFERENCES feedback_snapshots(token),
                user_id INTEGER NOT NULL, raining INTEGER NOT NULL CHECK(raining IN (0,1)),
                message_id INTEGER NOT NULL,
                first_reported_at TEXT NOT NULL, reported_at TEXT NOT NULL,
                PRIMARY KEY(token,user_id)
            );
            CREATE TABLE IF NOT EXISTS feedback_events (
                callback_id TEXT PRIMARY KEY NOT NULL,
                token TEXT NOT NULL REFERENCES feedback_snapshots(token),
                user_id INTEGER NOT NULL, raining INTEGER NOT NULL CHECK(raining IN (0,1)),
                message_id INTEGER NOT NULL, reported_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS feedback_event_time ON feedback_events(reported_at);
        ''')
        return connection
    except Exception:
        connection.close()
        raise


def _store_snapshots(chat_id, snapshots, now):
    connection = _connect()
    prepared = []
    try:
        with connection:
            for snapshot in snapshots:
                token = TOKEN_PREFIX + secrets.token_urlsafe(12)
                row = dict(snapshot, token=token, chat_id=chat_id, created_at=now.isoformat())
                connection.execute('''INSERT INTO feedback_snapshots
                    (token,chat_id,kind,latitude,longitude,label,location_id,settings_version,
                     observed_at,target_at,forecast_value,radar_value,radius_m,source,created_at)
                    VALUES (:token,:chat_id,:kind,:latitude,:longitude,:label,:location_id,:settings_version,
                            :observed_at,:target_at,:forecast_value,:radar_value,:radius_m,:source,:created_at)''', row)
                prepared.append((token, snapshot))
        return prepared
    finally:
        connection.close()


async def prepare_feedback(chat_id, snapshots):
    """Save the weather context and offer current-condition buttons per location.

    Invalid or unavailable feedback must never prevent the original weather send.
    Snapshot times without a timezone follow the bot's existing SGT convention.
    """
    try:
        chat_id = _integer(chat_id, 'chat ID')
        if chat_id == 0 or not isinstance(snapshots, (list, tuple)) or not 1 <= len(snapshots) <= 6:
            raise ValueError('One to six snapshots and a nonzero chat ID required')
        now = _utc_now()
        normalized = [_snapshot(item, now) for item in snapshots]
        prepared = await asyncio.to_thread(_store_snapshots, chat_id, normalized, now)
        rows = []
        for token, snapshot in prepared:
            place = snapshot['label']
            buttons = [
                InlineKeyboardButton(f'{place} · No rain', callback_data=f'rainfb:{token}:dry'),
                InlineKeyboardButton(f'{place} · Raining', callback_data=f'rainfb:{token}:wet'),
            ]
            if len(place) <= 12:
                rows.append(buttons)
            else:
                rows.extend([[button] for button in buttons])
        return InlineKeyboardMarkup(rows)
    except Exception as exc:
        # Avoid logging tokens, coordinates, labels or reporter identities.
        logger.warning('Weather feedback could not be prepared (%s)', type(exc).__name__)
        return None


def _record_report(token, chat_id, user_id, message_id, raining, now, sent, callback_id):
    connection = _connect()
    try:
        with connection:
            row = connection.execute('SELECT * FROM feedback_snapshots WHERE token=?', (token,)).fetchone()
            if row is None or row['chat_id'] != chat_id:
                raise FeedbackRejected('This button does not belong to this chat or is no longer available.')
            snapshot = dict(row)
            for key in ('observed_at', 'target_at'):
                snapshot[key] = datetime.fromisoformat(snapshot[key])
            _snapshot(snapshot, now)
            if now < sent or now >= sent + REPORT_WINDOW:
                verification.submit('attempt', verification.stamp(now), 'expired')
                raise FeedbackRejected('Reporting closed. Use a newer update.')
            saved = connection.execute('''INSERT INTO feedback_events
                (callback_id,token,user_id,raining,message_id,reported_at)
                VALUES (?,?,?,?,?,?) ON CONFLICT(callback_id) DO NOTHING''',
                (callback_id, token, user_id, int(raining), message_id, now.isoformat()))
            if not saved.rowcount:
                raise FeedbackRejected('Already saved.')
        verification.submit('attempt', verification.stamp(now), 'saved')
        return snapshot
    finally:
        connection.close()


async def _answer(query, text=None):
    try:
        await query.answer(text[:200] if text else None, show_alert=False)
    except Exception as exc:
        logger.warning('Weather feedback acknowledgement failed (%s)', type(exc).__name__)


async def handle_feedback(update, context):
    """Save an individual member's report without editing a group's shared message."""
    query = getattr(update, 'callback_query', None)
    if query is None:
        return
    try:
        now = _utc_now()
        queue = getattr(context, 'update_queue', None)
        if isinstance(queue, FeedbackQueue):
            now = queue.receipts.pop(query.id, now)
        data = query.data
        if not isinstance(data, str) or re.fullmatch(CALLBACK_PATTERN, data) is None:
            raise FeedbackRejected('Use a newer update to report current rain.')
        user = getattr(query, 'from_user', None)
        if user is None or getattr(user, 'is_bot', False):
            raise FeedbackRejected('A signed-in person must submit this report.')
        user_id = _integer(user.id, 'reporter ID', minimum=1)
        effective_user = getattr(update, 'effective_user', None)
        if effective_user is not None and effective_user.id != user_id:
            raise FeedbackRejected('The reporter could not be verified.')
        message = getattr(query, 'message', None)
        chat = getattr(message, 'chat', None)
        effective_chat = getattr(update, 'effective_chat', None)
        if chat is None or effective_chat is None or chat.id != effective_chat.id:
            raise FeedbackRejected('Please use this button in the chat where the weather update was sent.')
        chat_id = _integer(chat.id, 'chat ID')
        message_id = _integer(message.message_id, 'message ID', minimum=1)
        _, token, condition = data.split(':')
        snapshot = await asyncio.to_thread(_record_report, token, chat_id, user_id, message_id,
                                          condition == 'wet', now, _time(message.date), query.id)
    except FeedbackRejected as exc:
        await _answer(query, str(exc))
        return
    except (AttributeError, ValueError, TypeError):
        await _answer(query, 'This feedback button is invalid. Your report was not saved.')
        return
    except Exception as exc:
        logger.warning('Weather feedback could not be saved (%s)', type(exc).__name__)
        await _answer(query, 'Sorry, your report could not be saved. Please try again shortly.')
        return
    # Telegram shows a brief notice only to the reporter, without an OK dialog.
    condition_text = 'raining' if condition == 'wet' else 'not raining'
    await _answer(query, f'{snapshot["label"]} · {condition_text} · {now.astimezone(SGT):%H:%M:%S} SGT ✓')
