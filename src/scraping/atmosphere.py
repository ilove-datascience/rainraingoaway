"""Hourly atmospheric forecasts and receipt-safe observations for passive collection."""
from datetime import datetime, timezone, timedelta
import json

if __package__:
    from . import icon_wind, rainfall_schema
else:
    import icon_wind
    import rainfall_schema


SCHEMA = """
CREATE TABLE IF NOT EXISTS atmospheric_forecasts (
    source TEXT, received TEXT, valid TEXT, cells TEXT,
    PRIMARY KEY(source, received, valid));
CREATE INDEX IF NOT EXISTS atmospheric_valid ON atmospheric_forecasts(source,valid,received);
"""
GFS_GRID = [(a,b) for a in (1.11292,1.23007,1.34722,1.46437)
            for b in (103.59375,103.71094,103.82812,103.94531,104.0625)]
ICON = {
    'cape': ('J/kg', 0, 30000),
    'wind_gusts_10m': ('m/s', 0, 200),
    'dew_point_2m': ('\u00b0C', -120, 70),
    'cloud_cover_low': ('%', 0, 100),
}
for level in ('925hPa', '850hPa', '700hPa'):
    ICON['relative_humidity_' + level] = ('%', 0, 100)
    ICON['temperature_' + level] = ('\u00b0C', -120, 70)

GFS = {
    'total_column_integrated_water_vapour': ('kg/m\u00b2', 0, 200),
    'convective_inhibition': ('J/kg', -30000, 30000),
    'vertical_velocity_850hPa': ('m/s', -200, 200),
    'vertical_velocity_700hPa': ('m/s', -200, 200),
}
PROFILES = {
    'icon_atmosphere': ('icon_global', icon_wind.GRID, ICON),
    'gfs_atmosphere': ('gfs_global', GFS_GRID, GFS),
}


def live_gauges(payload):
    """Latest NEA batch only. Never assign a daily archive an earlier receipt."""
    batches = payload['data']['readings']
    if not batches:
        return
    if len(batches) != 1:
        raise ValueError('Expected one latest gauge batch')
    stamp = datetime.fromisoformat(batches[0]['timestamp'])
    day = stamp.astimezone(rainfall_schema.SGT).strftime('%Y%m%d')
    stations, readings, _ = rainfall_schema.parse_pages([payload], day)
    observed = stamp.astimezone(timezone.utc).isoformat()
    for (sid, _), mm in readings.items():
        site = stations[sid]
        yield sid, observed, dict(mm_5min=mm, coords=[float(site['latitude']), float(site['longitude'])])


def airport(row):
    """Keep optional METAR fields in provider form, including visibility qualifiers."""
    return {key: row.get(key) for key in (
        'temp', 'dewp', 'visib', 'clouds', 'wxString', 'cover', 'wdir', 'wspd',
        'wgst', 'metarType', 'lat', 'lon', 'elev')}


def available(db, source, issued):
    """Return two bracketing hours from a single forecast received by issue."""
    if source not in PROFILES or issued.tzinfo is None:
        raise ValueError('Expected a known profile and timezone-aware issue')
    issued = issued.astimezone(timezone.utc)
    hour = issued.replace(minute=0, second=0, microsecond=0).isoformat()
    rows = db.execute("""SELECT received,valid,cells FROM atmospheric_forecasts
        WHERE source=? AND valid>=? AND received=(
            SELECT max(received) FROM atmospheric_forecasts
            WHERE source=? AND valid=? AND received<=?)
        ORDER BY valid LIMIT 2""", (source, hour, source, hour, issued.isoformat())).fetchall()
    return [(r,t,json.loads(c)) for r,t,c in rows] if len(rows) == 2 else []


def observations_at(db, source, issued, max_age):
    """Latest known version per station, excluding late receipts and stale observations."""
    if source not in ('live_rainfall', 'pressure') or issued.tzinfo is None:
        raise ValueError('Expected a measured source and timezone-aware issue')
    at = issued.astimezone(timezone.utc)
    rows = db.execute("""SELECT station,observed,received,payload FROM observations
        WHERE source=? AND received BETWEEN ? AND ? AND observed BETWEEN ? AND ?
        ORDER BY observed,received""", (source, (at-max_age).isoformat(), at.isoformat(),
                                      (at-max_age).isoformat(), at.isoformat()))
    return {sid: (obs, rec, json.loads(body)) for sid,obs,rec,body in rows}


def gauge_timing(db):
    """First receipt of each distinct batch. Individual stations may arrive later."""
    batches = db.execute("""SELECT latest, min(received) FROM polls
        WHERE source='live_rainfall' AND outcome='ok' AND latest IS NOT NULL
        GROUP BY latest ORDER BY latest""")
    previous = None
    late = future = missing = total = within_five = 0
    for observed, received in batches:
        total += 1
        observed = datetime.fromisoformat(observed)
        lag = datetime.fromisoformat(received) - observed
        if previous is not None:
            missing += max(0, (observed-previous)//timedelta(minutes=5)-1)
        previous = observed
        if lag < timedelta(0):
            future += 1
        elif lag <= timedelta(minutes=5):
            within_five += 1
        elif lag > timedelta(minutes=10):
            late += 1
    return dict(distinct_batches=total, missing_between_batches=missing,
                received_within_5min=within_five, received_after_10min=late,
                future_timestamps=future)
