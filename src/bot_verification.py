"""Best-effort passive verification. Only the background consumer touches disk."""
import hashlib
import json
import logging
import math
import queue
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import verification_diagnostics as diagnostics
from masking import lowerLat, upperLat, lowerLong, upperLong, lat_long_to_pixel

LOG = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parents[1] / 'data'
SGT = timezone(timedelta(hours=8))
_events = queue.Queue(maxsize=4096)
_enabled = False


def now():
    return datetime.now(SGT).replace(tzinfo=None)


def stamp(t):
    if isinstance(t, str):
        t = datetime.fromisoformat(t)
    if t.tzinfo:
        t = t.astimezone(SGT).replace(tzinfo=None)
    return t.isoformat(' ')


def cell(lat, lon, width, height):
    x, y = lat_long_to_pixel(float(lat), float(lon), width, height)
    return f'{width},{height},{x},{y}'


def center(site):
    w, h, x, y = map(int, site.split(','))
    return (upperLat - (upperLat-lowerLat)*y/(h-1),
            lowerLong + (upperLong-lowerLong)*x/(w-1))


def submit(kind, *values):
    if not _enabled:
        return
    try:
        _events.put_nowait((kind, values))
    except queue.Full:
        LOG.warning('Verification queue full, skipped %s', kind)


def record_point(row, prediction, observed, forecast, radius):
    if not _enabled:
        return
    try:
        if row['mode'] != 'automatic' or not row['alerts_enabled']:
            return
        h, w = prediction['actual_radar'].shape
        site = cell(row['latitude'], row['longitude'], w, h)
        x, y = lat_long_to_pixel(float(row['latitude']), float(row['longitude']), w, h)
        central = float(prediction['actual_radar'][h-1-y, x])
        target = ready = None
        if forecast is not None:
            target = stamp(prediction['next_tick'])
            ready = stamp(prediction['generated_at'])
        submit('point', site, stamp(prediction['observed_at']), observed, radius, target,
               ready, forecast, None if forecast is None else int(forecast >= .003), central)
        if forecast is not None and 'rain_probability' in prediction:
            submit('diagnostics', site, stamp(prediction['observed_at']), target, ready,
                   prediction.get('checkpoint'), prediction.get('input_frames', []),
                   *diagnostics.sample(prediction, x, y))
    except Exception as exc:
        LOG.warning('Verification sample skipped (%s)', type(exc).__name__)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def record_delivery(markup, accepted, count):
    if not _enabled:
        return
    try:
        tokens = {digest(button.callback_data.split(':')[1])
                  for row in markup.inline_keyboard for button in row} if markup else set()
        submit('delivery', stamp(accepted), count, sorted(tokens))
    except Exception as exc:
        LOG.warning('Verification receipt skipped (%s)', type(exc).__name__)


SCHEMA = diagnostics.SCHEMA + """
CREATE TABLE IF NOT EXISTS points(
 site TEXT, observed TEXT, radar REAL, radius INTEGER, target TEXT,
 generated TEXT, forecast REAL, wet INTEGER, central REAL, PRIMARY KEY(site,observed));
CREATE INDEX IF NOT EXISTS target_idx ON points(target,site);
CREATE TABLE IF NOT EXISTS weather_files(tick TEXT, saved TEXT, PRIMARY KEY(tick,saved));
CREATE TABLE IF NOT EXISTS gauges(
 site TEXT, tick TEXT, station TEXT, km REAL, mm REAL, PRIMARY KEY(site,tick));
CREATE TABLE IF NOT EXISTS deliveries(accepted TEXT, items INTEGER, buttons INTEGER);
CREATE TABLE IF NOT EXISTS offers(token_hash TEXT PRIMARY KEY, accepted TEXT);
CREATE TABLE IF NOT EXISTS attempts(at TEXT, outcome TEXT);
CREATE VIEW IF NOT EXISTS verification AS
 SELECT f.*, t.radar AS target_radar, t.central AS target_center,
        p.radar AS previous_radar, n.radar AS later_radar,
        g.station, g.km, g.mm AS target_mm, a.mm AS previous_mm, b.mm AS later_mm
 FROM points f
 LEFT JOIN points t ON t.site=f.site AND t.observed=f.target
 LEFT JOIN points p ON p.site=f.site AND p.observed=datetime(f.target,'-5 minutes')
 LEFT JOIN points n ON n.site=f.site AND n.observed=datetime(f.target,'+5 minutes')
 LEFT JOIN gauges g ON g.site=f.site AND g.tick=f.target
 LEFT JOIN gauges a ON a.site=f.site AND a.tick=datetime(f.target,'-5 minutes') AND a.station=g.station
 LEFT JOIN gauges b ON b.site=f.site AND b.tick=datetime(f.target,'+5 minutes') AND b.station=g.station
 WHERE f.forecast IS NOT NULL;
"""


def save(db, kind, values):
    if kind == 'point':
        # Radar-only observations can precede inference. Keep the first forecast.
        db.execute("""INSERT INTO points VALUES(?,?,?,?,?,?,?,?,?)
            ON CONFLICT(site,observed) DO UPDATE SET target=excluded.target,
            generated=excluded.generated, forecast=excluded.forecast, wet=excluded.wet
            WHERE points.forecast IS NULL AND excluded.forecast IS NOT NULL""", values)
    elif kind == 'delivery':
        accepted, items, hashes = values
        db.execute('INSERT INTO deliveries VALUES(?,?,?)', (accepted, items, len(hashes)))
        db.executemany('INSERT OR IGNORE INTO offers VALUES(?,?)', [(h, accepted) for h in hashes])
    elif kind == 'attempt':
        db.execute('INSERT INTO attempts VALUES(?,?)', values)
    elif kind == 'weather':
        db.execute('INSERT OR IGNORE INTO weather_files VALUES(?,?)', values)
    elif kind == 'input_attempt':
        db.execute('INSERT INTO input_attempts VALUES(?,?,?)', values)
    elif kind == 'diagnostics':
        diagnostics.save(db, values, DATA / 'environment')


def nearest(site, stations):
    lat, lon = map(math.radians, center(site))
    def distance(key):
        s = stations[key]
        y, x = map(math.radians, (float(s['latitude']), float(s['longitude'])))
        a = math.sin((lat-y)/2)**2 + math.cos(lat)*math.cos(y)*math.sin((lon-x)/2)**2
        return 12742.0176 * math.asin(math.sqrt(min(1, a)))
    return min((distance(key), key) for key in stations)


def reconcile(db, folder, today):
    """Join only requested ticks from completed operational archives, including after restart."""
    from scraping.rainfall_schema import parse_pages
    pending = {}
    for site, tick in db.execute("""WITH wanted AS (
        SELECT site,target AS tick FROM points WHERE target IS NOT NULL
        UNION SELECT site,datetime(target,'-5 minutes') FROM points WHERE target IS NOT NULL
        UNION SELECT site,datetime(target,'+5 minutes') FROM points WHERE target IS NOT NULL)
        SELECT site,tick FROM wanted LEFT JOIN gauges USING(site,tick)
        WHERE tick < ? AND station IS NULL""", (today.isoformat(),)):
        pending.setdefault(tick[:10].replace('-', ''), []).append((site,tick))
    for day, rows in pending.items():
        path = folder / f'rainfall_{day}.json'
        if not path.is_file():
            continue
        try:
            stations, obs, _ = parse_pages(json.loads(path.read_text(encoding='utf8'))['pages'], day)
            distances = {site: nearest(site, stations) for site in {s for s, _ in rows}}
            with db:
                for site,tick in rows:
                    km, sid = distances[site]
                    key = datetime.fromisoformat(tick).strftime('%Y%m%d%H%M')
                    db.execute('INSERT OR IGNORE INTO gauges VALUES(?,?,?,?,?)',
                               (site, tick, sid, km, obs.get((sid,key))))
        except Exception as exc:
            LOG.warning('Verification gauge day %s unavailable (%s)', day, type(exc).__name__)


def maintain(db):
    cutoff = stamp(now() - timedelta(days=90))
    with db:
        for table, field in [('model_inputs','observed'),('model_outputs','observed'),
                             ('input_attempts','recorded'),('points','observed'),('gauges','tick'),('offers','accepted'),
                             ('attempts','at'),('deliveries','accepted'),('weather_files','saved')]:
            db.execute(f'DELETE FROM {table} WHERE {field} < ?', (cutoff,))
    reconcile(db, DATA / 'environment' / 'rainfall', now().date())


def worker():
    while True:
        try:
            with closing(sqlite3.connect(DATA / 'verification.sqlite3', timeout=2)) as db:
                db.executescript(SCHEMA)
                due = time.monotonic() + 30
                while True:
                    if time.monotonic() >= due:
                        maintain(db)
                        due = time.monotonic() + 3600
                    try:
                        event = _events.get(timeout=10)
                    except queue.Empty:
                        continue
                    with db:
                        save(db, *event)
        except Exception as exc:
            LOG.warning('Verification worker retrying in 30s (%s)', type(exc).__name__)
            time.sleep(30)


def start():
    global _enabled
    if not _enabled:
        threading.Thread(target=worker, name='passive-verification', daemon=True).start()
        _enabled = True
