from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from scraping import icon_wind as icon, observations as o


T = datetime(2026, 12, 27, 23, 5, tzinfo=timezone.utc)


@pytest.fixture
def db():
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.executescript(o.SCHEMA)
        yield conn


@pytest.fixture
def payload():
    times = [int(T.replace(minute=0).timestamp()) + 3600*i for i in range(6)]
    units = {key: 'm/s' if 'speed' in key else '\u00b0' for key in icon.FIELDS}
    return [dict(latitude=a, longitude=b, hourly_units=dict(time='unixtime', **units),
                 hourly=dict(time=times[:], **{key: [0]*6 for key in icon.FIELDS}))
            for a, b in icon.GRID]


def test_forecasts_are_separate_and_point_in_time(db, payload):
    o.archive(db, icon.SOURCE, T.isoformat(), payload, 100)
    payload[0]['hourly']['wind_speed_850hPa'][0] = 6
    later = T + timedelta(minutes=10)
    o.archive(db, icon.SOURCE, later.isoformat(), payload, 101)
    assert db.execute('SELECT count(*) FROM observations').fetchone() == (0,)
    assert icon.available(db, T - timedelta(seconds=1)) == []
    a, b = icon.available(db, T.astimezone(o.SGT))
    assert len(a[2]) == len(b[2]) == 19
    assert a[2][0]['wind_speed_850hPa'] == 0
    assert b[1] == '2026-12-28T00:00:00+00:00'
    assert icon.available(db, later)[0][2][0]['wind_speed_850hPa'] == 6
    assert icon.available(db, T + timedelta(hours=5)) == []
    with pytest.raises(ValueError):
        icon.available(db, T.replace(tzinfo=None))
    stats = o.status(db)[icon.SOURCE]
    assert stats['successes'] == 2 and stats['decoded_bytes'] == 201
    assert stats['max_success_gap_s'] == 600


@pytest.mark.parametrize('problem', ['short','duplicate','missing','badtime','units','nan','stale'])
def test_incomplete_snapshot_is_not_available(db, payload, problem):
    last = payload[-1]
    if problem == 'short':
        payload.pop()
    elif problem == 'duplicate':
        payload[-1] = payload[0]
    elif problem == 'missing':
        last['hourly']['wind_speed_925hPa'][1] = None
    elif problem == 'badtime':
        last['hourly']['time'][0] += 1
    elif problem == 'units':
        last['hourly_units']['wind_speed_10m'] = 'knots'
    elif problem == 'nan':
        last['hourly']['wind_direction_700hPa'][1] = float('nan')
    elif problem == 'stale':
        for row in payload:
            row['hourly']['time'] = [t - 7200 for t in row['hourly']['time']]
    o.archive(db, icon.SOURCE, T.isoformat(), payload)
    assert db.execute('SELECT count(*) FROM wind_forecasts').fetchone() == (0,)
    stats = o.status(db)[icon.SOURCE]
    assert stats['attempts'] == 1 and stats['successes'] == 0
