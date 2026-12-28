"""Passive, timestamped weather archive. Never called to make a forecast."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import queue
import sqlite3
import threading
import time

import requests
if __package__:
    from . import atmosphere, icon_wind, rainfall_schema
else:
    import atmosphere, icon_wind, rainfall_schema

LOG = logging.getLogger(__name__)
DB = Path(__file__).resolve().parents[2] / 'data' / 'observations.sqlite3'
SGT = timezone(timedelta(hours=8))
INTERVAL = {'lightning': 120, 'live_rainfall': 120, 'pressure': 300, icon_wind.SOURCE: 3600,
            **dict.fromkeys(atmosphere.PROFILES, 3600)}
WIND = {'wind-direction': 'degrees', 'wind-speed': 'knots'}
_pending = queue.Queue(64)
_started = False
SCHEMA = icon_wind.SCHEMA + atmosphere.SCHEMA + """
CREATE TABLE IF NOT EXISTS observations (
 source TEXT, station TEXT, observed TEXT, received TEXT, revision TEXT, payload TEXT,
 PRIMARY KEY(source,station,observed,received));
CREATE INDEX IF NOT EXISTS observation_age ON observations(received);
CREATE TABLE IF NOT EXISTS polls (
 source TEXT, received TEXT, outcome TEXT, latest TEXT, records INTEGER,
 inserted INTEGER, bytes INTEGER, PRIMARY KEY(source,received));
CREATE INDEX IF NOT EXISTS poll_age ON polls(received);
CREATE VIEW IF NOT EXISTS latest_observations AS
 SELECT * FROM (SELECT *,row_number() OVER (
 PARTITION BY source,station,observed ORDER BY received DESC) AS rank
 FROM observations) WHERE rank=1;
"""


def utc():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Timestamp missing zone')
    return dt.astimezone(timezone.utc).isoformat()


def number(value, low, high):
    if isinstance(value, bool) or not low <= float(value) <= high:
        raise ValueError('Invalid measurement')
    return float(value)


def location(item):
    return [number(item['latitude'], -90, 90), number(item['longitude'], -180, 180)]


def parse(source, payload):
    if source == 'pressure':
        for row in payload:
            station = row['icaoId']
            if station not in ('WSSS', 'WSSL') or row.get('altim') is None:
                continue
            observed = datetime.fromtimestamp(row['obsTime'], timezone.utc).isoformat()
            yield station, observed, dict(qnh_hpa=number(row['altim'], 850, 1100),
                provider_receipt=timestamp(row['receiptTime']), raw=row['rawOb'],
                metar=atmosphere.airport(row))
        return
    if payload['code'] != 0:
        raise ValueError('NEA feed error')
    if source == 'live_rainfall':
        yield from atmosphere.live_gauges(payload)
        return
    data = payload['data']
    if source == 'lightning':
        for r in data['records']:
            strikes = []
            for reading in r['item']['readings']:
                strikes.append([timestamp(reading['datetime']), reading['type'], *location(reading['location'])])
            # An empty observation is different from no observation.
            yield 'SG', timestamp(r['datetime']), dict(updated=timestamp(r['updatedTimestamp']),
                                                       strikes=sorted(strikes))
        return
    if data['readingUnit'] != WIND[source]:
        raise ValueError('Unexpected wind unit')
    stations = {s['id']: s for s in data['stations']}
    for batch in data['readings']:
        observed = timestamp(batch['timestamp'])
        for row in batch['data']:
            station = row['stationId']
            if row['value'] is not None:
                value = number(row['value'], 0, 360 if source == 'wind-direction' else 300)
                yield station, observed, dict(value=value, unit=WIND[source],
                    coords=location(stations[station]['location']))


def fetch(source):
    if source == icon_wind.SOURCE:
        url, params = icon_wind.URL, icon_wind.params()
    elif source in atmosphere.PROFILES:
        url, params = icon_wind.URL, icon_wind.params(*atmosphere.PROFILES[source])
    elif source == 'live_rainfall':
        url, params = rainfall_schema.URL, {}
    elif source == 'lightning':
        url = 'https://api-open.data.gov.sg/v2/real-time/api/weather'
        # Recent overlapping page catches missed two-minute updates.
        params = dict(api='lightning', date=datetime.now(SGT).strftime('%Y-%m-%dT%H:%M:%S'))
    elif source == 'pressure':
        url = 'https://aviationweather.gov/api/data/metar'
        params = dict(ids='WSSS,WSSL', format='json', hours=2)
    else:
        raise ValueError('Unknown source')
    with requests.get(url, params=params, headers={'User-Agent':'Rainraingoaway-archive/1.0'},
                      timeout=(5, 15)) as response:
        response.raise_for_status()
        return response.json() if response.status_code != 204 else None, len(response.content)


def archive(db, source, received, payload, size=None, error=None):
    rows = []
    forecasts = []
    try:
        if source == icon_wind.SOURCE and payload is not None:
            forecasts = icon_wind.unpack(payload, received)
        elif source in atmosphere.PROFILES and payload is not None:
            _, grid, fields = atmosphere.PROFILES[source]
            forecasts = icon_wind.unpack(payload, received, grid, fields)
        elif payload is not None:
            rows = list(parse(source, payload))
    except Exception as exc:
        error = type(exc).__name__
    with db:
        insert = ('INSERT INTO atmospheric_forecasts VALUES(?,?,?,?)'
                  if source in atmosphere.PROFILES else 'INSERT INTO wind_forecasts VALUES(?,?,?,?)')
        db.executemany(insert,
                       [(source, received, valid, cells) for valid, cells in forecasts])
        inserted = len(forecasts)
        for station, observed, fields in rows:
            body = json.dumps(fields, sort_keys=True, separators=(',', ':'), allow_nan=False)
            revision = hashlib.sha256(body.encode()).hexdigest()
            previous = db.execute("""SELECT revision FROM observations
                WHERE source=? AND station=? AND observed=? ORDER BY received DESC LIMIT 1""",
                (source, station, observed)).fetchone()
            if previous == (revision,):
                continue
            inserted += db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?)',
                                   (source, station, observed, received, revision, body)).rowcount
        outcome = error or ('ok' if rows or forecasts else 'no_data')
        db.execute('INSERT INTO polls VALUES(?,?,?,?,?,?,?)',
                   (source, received, outcome, max((r[1] for r in rows), default=None),
                    len(rows) + len(forecasts), inserted, size))
    if outcome != 'ok':
        LOG.warning('Weather archive %s: %s', source, outcome)


def capture_wind(url, payload, error=None):
    """Reuse live requests before temperature/humidity matching can drop wind rows."""
    if _started:
        try:
            _pending.put_nowait((url.rsplit('/', 1)[-1], utc(), payload, None, error))
        except queue.Full:
            LOG.warning('Wind archive queue full')


def collect(db, source):
    try:
        payload, size = fetch(source)
    except Exception as exc:
        archive(db, source, utc(), None, error=type(exc).__name__)
    else:
        archive(db, source, utc(), payload, size)


def run():
    due = dict.fromkeys(INTERVAL, 0)
    prune = 0
    while True:
        try:
            with closing(sqlite3.connect(DB, timeout=3)) as db:
                db.executescript(SCHEMA)
                while True:
                    for source, interval in INTERVAL.items():
                        if time.monotonic() >= due[source]:
                            due[source] = time.monotonic() + interval
                            collect(db, source)
                    if time.monotonic() >= prune:
                        cutoff = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
                        with db:
                            db.execute('DELETE FROM observations WHERE received < ?', (cutoff,))
                            db.execute('DELETE FROM polls WHERE received < ?', (cutoff,))
                            db.execute('DELETE FROM atmospheric_forecasts WHERE received < ?', (cutoff,))
                            db.execute('DELETE FROM wind_forecasts WHERE received < ?', (cutoff,))
                        prune = time.monotonic() + 3600
                    try:
                        event = _pending.get(timeout=max(0, min(due.values())-time.monotonic()))
                    except queue.Empty:
                        continue
                    archive(db, *event)
        except Exception as exc:
            LOG.warning('Weather archive retry in 30s (%s)', type(exc).__name__)
            time.sleep(30)


def start():
    global _started
    if not _started:
        threading.Thread(target=run, name='weather-archive', daemon=True).start()
        _started = True


def status(db):
    result = {}
    for source in (*INTERVAL, *WIND):
        attempts, successes, latest, last_ok, size = db.execute("""
            SELECT count(*),sum(outcome='ok'),max(latest),
            max(CASE WHEN outcome='ok' THEN received END), sum(bytes)
            FROM polls WHERE source=?""", (source,)).fetchone()
        gap = db.execute("""SELECT max((julianday(received)-julianday(prev))*86400)
            FROM (SELECT received,lag(received) OVER (ORDER BY received) prev
            FROM polls WHERE source=? AND outcome='ok')""", (source,)).fetchone()[0]
        result[source] = dict(attempts=attempts, successes=successes or 0,
            latest_utc=latest, last_success_utc=last_ok,
            max_success_gap_s=round(gap,1) if gap is not None else None, decoded_bytes=size)
    result['live_rainfall']['timing'] = atmosphere.gauge_timing(db)
    result[icon_wind.SOURCE]['latest_valid_utc'] = db.execute(
        'SELECT max(valid) FROM wind_forecasts WHERE source=?', (icon_wind.SOURCE,)).fetchone()[0]
    for source in atmosphere.PROFILES:
        result[source]['latest_valid_utc'] = db.execute(
            'SELECT max(valid) FROM atmospheric_forecasts WHERE source=?', (source,)).fetchone()[0]
    return result


if __name__ == '__main__':
    with closing(sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)) as connection:
        print(json.dumps(status(connection),indent=2))
