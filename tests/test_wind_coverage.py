from datetime import datetime
import sqlite3

from scraping import observations as o
from wind_coverage import match, pairs


def test_wind_as_of():
    db = sqlite3.connect(':memory:')
    db.executescript(o.SCHEMA)
    tick = datetime.fromisoformat('2026-12-27T03:00:00+00:00')
    def add(source, minute, observed='02:59', station='S199'):
        db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?)',
                   (source, station, '2026-12-27T'+observed+':00+00:00',
                    '2026-12-27T03:0'+str(minute)+':00+00:00', 'hash',
                    '{"coords":[1.3,104],"value":'+str(minute)+'}'))
    add('wind-direction', 0)
    add('wind-speed', 1)
    add('wind-direction', 3)
    for source in ('wind-direction', 'wind-speed'):
        add(source, 1, '03:01', 'future')
        add(source, 1, '02:49', 'stale')
    assert pairs(db,tick,tick) == {}
    result = pairs(db,tick,tick.replace(minute=2))
    assert list(result) == ['S199']
    assert result['S199']['degrees'] == 0 and result['S199']['knots'] == 1
    db.close()


def test_exact_location_and_time_only():
    r = dict(timestamp='2026-12-27T10:58:00+08:00', station_id='S24', latitude='1.3',
             longitude='104', humidity='90', temperature='25')
    w = dict(coords=[1.3,104], observed='2026-12-27T03:00:00+00:00')
    assert match([r], {'S199':w}) == (['S24'], {'S24':'S199'})
    assert match([r], {'S199':w,'other':w})[1] == {}
    for changed in [dict(latitude='1.3001'), dict(wind_dir='0'),
                    dict(timestamp='2026-12-27T10:57:00+08:00')]:
        assert match([{**r,**changed}], {'S199':w})[1] == {}
