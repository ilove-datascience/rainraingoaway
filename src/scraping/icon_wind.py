"""Passive DWD ICON Global forecasts via Open-Meteo, CC BY 4.0."""
from datetime import datetime, timezone
import json
import math

URL = 'https://api.open-meteo.com/v1/forecast'
SOURCE = 'icon_global'
SCHEMA = """
CREATE TABLE IF NOT EXISTS wind_forecasts (
    source TEXT, received TEXT, valid TEXT, cells TEXT,
    PRIMARY KEY(source, received, valid));
CREATE INDEX IF NOT EXISTS wind_valid ON wind_forecasts(source,valid,received);
"""

LEVELS = ('10m', '925hPa', '850hPa', '700hPa')
FIELDS = [f'wind_{kind}_{level}' for level in LEVELS for kind in ('speed', 'direction')]
# Distinct native cells found by probing a fixed Singapore bounding box.
GRID = [
    (1.09258, 103.75474), (1.09764, 103.56622), (1.14388, 104.03426),
    (1.14860, 103.84556), (1.15354, 103.65688), (1.23741, 104.03656),
    (1.24217, 103.84797), (1.24713, 103.65939), (1.29366, 104.12763),
    (1.29829, 103.93888), (1.30313, 103.75015), (1.30819, 103.56143),
    (1.38705, 104.12988), (1.39171, 103.94123), (1.39658, 103.75261),
    (1.40167, 103.56400), (1.44794, 104.03224), (1.45269, 103.84345),
    (1.45765, 103.65468),
]


WIND_FIELDS = {k: ('m/s', 0, 200) if 'speed' in k else ('\u00b0', 0, 360) for k in FIELDS}


def params(model=SOURCE, grid=GRID, fields=FIELDS):
    return dict(latitude=','.join(str(a) for a, _ in grid),
                longitude=','.join(str(b) for _, b in grid),
                models=model, cell_selection='nearest', elevation=','.join(['nan'] * len(grid)),
                hourly=','.join(fields), wind_speed_unit='ms', timeformat='unixtime',
                timezone='GMT', forecast_hours=6)


def unpack(payload, received, grid=GRID, fields=WIND_FIELDS):
    """Only publish complete snapshots. Valid time is not observation or receipt time."""
    if not isinstance(payload, list) or len(payload) != len(grid):
        raise ValueError('Incomplete grid')
    times = payload[0]['hourly']['time']
    now = datetime.fromisoformat(received).timestamp()
    if (len(times) != 6 or times[0] % 3600 or not 0 <= now - times[0] < 7200
            or any(t != times[0] + 3600*i for i, t in enumerate(times))):
        raise ValueError('Invalid forecast hours')
    hours = [[] for _ in times]
    for row, (lat, lon) in zip(payload, grid):
        if not (abs(row['latitude']-lat) < .001 and abs(row['longitude']-lon) < .001):
            raise ValueError('Unexpected grid cell')
        units, data = row['hourly_units'], row['hourly']
        if units['time'] != 'unixtime' or data['time'] != times:
            raise ValueError('Inconsistent timestamps')
        for key, (unit, low, high) in fields.items():
            if units[key] != unit or len(data[key]) != len(times):
                raise ValueError('Unexpected units or shape')
            for v in data[key]:
                if type(v) not in (float, int) or not math.isfinite(v) or not low <= v <= high:
                    raise ValueError('Missing or invalid forecast value')
        for i, cells in enumerate(hours):
            cells.append(dict(latitude=row['latitude'], longitude=row['longitude'],
                              **{key: data[key][i] for key in fields}))
    return [(datetime.fromtimestamp(t, timezone.utc).isoformat(),
             json.dumps(cells, separators=(',', ':'))) for t, cells in zip(times, hours)]


def available(db, issued):
    """Latest snapshot received by issue covering the current and next UTC hour."""
    if issued.tzinfo is None:
        raise ValueError('Timezone required')
    issued = issued.astimezone(timezone.utc)
    first = issued.replace(minute=0, second=0, microsecond=0).isoformat()
    rows = db.execute("""SELECT received, valid, cells FROM wind_forecasts
        WHERE source=? AND valid>=? AND received=(
            SELECT max(received) FROM wind_forecasts
            WHERE source=? AND valid=? AND received<=?)
        ORDER BY valid LIMIT 2""", (SOURCE, first, SOURCE, first, issued.isoformat())).fetchall()
    return [(r, t, json.loads(c)) for r, t, c in rows] if len(rows) == 2 else []
