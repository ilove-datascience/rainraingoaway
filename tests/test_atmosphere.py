from contextlib import closing
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from scraping import atmosphere as a, observations as o, icon_wind


T = datetime(2026, 12, 28, 16, 5, tzinfo=timezone.utc)
AGE = timedelta(minutes=15)


@pytest.fixture
def db():
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.executescript(o.SCHEMA)
        yield conn


def rain(mm):
    stations = [dict(id=s, name=s, location=dict(latitude=1.3, longitude=103.8))
                for s in ('S1','S2')]
    batch = dict(timestamp='2026-12-29T00:00:00+08:00', data=[
        dict(stationId='S1', value=mm), dict(stationId='S2', value=None)])
    return dict(code=0, data=dict(readings=[batch], stations=stations,
                                 readingType='TB1 Rainfall 5 Minute Total F', readingUnit='mm'))


def test_gauges_first_receipt_duplicates_and_late_corrections(db):
    for minute, value in enumerate([0, 0, .2, 0]):
        o.archive(db, 'live_rainfall', (T+timedelta(minutes=minute)).isoformat(), rain(value))
    def available(minute):
        return a.observations_at(db, 'live_rainfall', T+timedelta(minutes=minute), AGE)
    assert available(-1) == {}
    assert list(available(0)) == ['S1']
    assert available(1)['S1'][1] == T.isoformat()
    assert available(1)['S1'][2]['mm_5min'] == 0
    assert available(2)['S1'][2]['mm_5min'] == .2
    assert available(3)['S1'][2]['mm_5min'] == 0
    assert available(11) == {}
    assert db.execute('SELECT sum(inserted) FROM polls').fetchone()[0] == 3


def test_gauge_future_and_bad_amount(db):
    o.archive(db,'live_rainfall', T.isoformat(),rain(-1))
    assert o.status(db)['live_rainfall']['successes'] == 0
    future = rain(.1)
    future['data']['readings'][0]['timestamp'] = '2026-12-29T00:15:00+08:00'
    o.archive(db,'live_rainfall',(T+timedelta(seconds=1)).isoformat(),future)
    assert a.observations_at(db,'live_rainfall',T+timedelta(minutes=1),AGE) == {}


def test_airport_preserves_qualifiers_and_unknowns(db):
    row = dict(icaoId='WSSL', obsTime=T.timestamp(), receiptTime=T.isoformat(),
               rawOb='METAR WSSL', altim=1009, visib='6+', temp=26, dewp=24,
               clouds=[dict(cover='FEW',base=1400)])
    o.archive(db,'pressure',T.isoformat(),[row])
    data = a.observations_at(db,'pressure',T,AGE)['WSSL'][2]
    assert data['qnh_hpa'] == 1009 and data['raw'] == row['rawOb']
    assert data['metar']['visib'] == '6+' and data['metar']['wxString'] is None
    assert data['metar']['clouds'] == row['clouds']


@pytest.mark.parametrize('source', a.PROFILES)
def test_grids_never_mix_and_replay_respects_receipt(db, source):
    model, grid, fields = a.PROFILES[source]
    params = icon_wind.params(model, grid, fields)
    assert params['models'] == model and len(params['longitude'].split(',')) == len(grid)
    times = [int(T.replace(minute=0).timestamp())+i*3600 for i in range(6)]
    units = {k: spec[0] for k,spec in fields.items()}
    key = 'cape' if model == 'icon_global' else 'vertical_velocity_850hPa'
    rows = [dict(latitude=x, longitude=y, hourly_units=dict(time='unixtime', **units),
                 hourly=dict(time=times, **{k: [0]*6 for k in fields})) for x,y in grid]
    o.archive(db,source,T.isoformat(),rows)
    rows[0]['hourly'][key][0] = -0.3 if source=='gfs_atmosphere' else 123
    later = T+timedelta(minutes=2)
    o.archive(db,source,later.isoformat(),rows)
    assert a.available(db,source,T-timedelta(seconds=1)) == []
    assert a.available(db,source,T.astimezone(o.SGT))[0][2][0][key] == 0
    assert a.available(db,source,later)[0][2][0][key] != 0
    assert a.available(db,source,T+timedelta(hours=5)) == []
    assert icon_wind.available(db,T) == []
    assert db.execute('SELECT count(*) FROM atmospheric_forecasts').fetchone()[0] == 12
    rows[0]['hourly'][key][0] = None
    o.archive(db,source,(later+AGE).isoformat(),rows)
    assert o.status(db)[source]['successes'] == 2
    assert db.execute('SELECT count(*) FROM atmospheric_forecasts').fetchone()[0] == 12
    with pytest.raises(ValueError):
        a.available(db,source,T.replace(tzinfo=None))


def test_timing_counts_distinct_observations_and_gaps(db):
    o.archive(db, 'live_rainfall', T.isoformat(), rain(0))
    o.archive(db, 'live_rainfall', (T+AGE).isoformat(), rain(0))
    newer = rain(.2)
    newer['data']['readings'][0]['timestamp'] = '2026-12-29T00:10:00+08:00'
    o.archive(db, 'live_rainfall', (T+AGE+timedelta(seconds=1)).isoformat(), newer)
    assert o.status(db)['live_rainfall']['timing'] == dict(
        distinct_batches=2, missing_between_batches=1, received_within_5min=1,
        received_after_10min=1, future_timestamps=0)
