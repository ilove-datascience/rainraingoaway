import json
import queue
import sqlite3
from unittest.mock import patch

import pytest
from scraping import observations as o

T = '2026-12-27T02:00:00+00:00'
L = '2026-12-27T10:00:00+08:00'


@pytest.fixture
def db():
    conn = sqlite3.connect(':memory:')
    conn.executescript(o.SCHEMA)
    yield conn
    conn.close()


def flash(rows):
    return dict(code=0, data=dict(records=[dict(datetime=L, updatedTimestamp=L, item=dict(readings=rows))]))


def test_lightning_empty_revisions_and_missing(db):
    strike = dict(datetime=L, type='C', location=dict(latitude='1.31',longitude='103.8'))
    for minute, payload in enumerate([flash([]),flash([]),flash([strike]),None,flash([strike])]):
        o.archive(db,'lightning',T.replace('02:00',f'02:0{minute}'),payload)
    assert db.execute('SELECT inserted FROM polls ORDER BY received').fetchall()==[(1,),(0,),(1,),(0,),(0,)]
    assert db.execute('SELECT count(*) FROM observations').fetchone()==(2,)
    received,body=db.execute('SELECT received,payload FROM latest_observations').fetchone()
    assert json.loads(body)['strikes']==[[T,'C',1.31,103.8]]
    assert received==T.replace('02:00','02:02')
    assert o.status(db)['lightning']['max_success_gap_s']==120
    o.archive(db,'lightning',T.replace('02:00','02:05'),flash([]))
    latest = db.execute('SELECT payload FROM latest_observations').fetchone()[0]
    assert json.loads(latest)['strikes'] == []
    assert db.execute('SELECT count(*) FROM observations').fetchone() == (3,)


def test_metar(db):
    record=dict(icaoId='WSSS', obsTime=int(o.datetime.fromisoformat(T).timestamp()),
                receiptTime=L, altim=1009, rawOb='METAR WSSS Q1009')
    o.archive(db,'pressure',T,[record,dict(record,icaoId='WSSL'),dict(record,icaoId='TEST')])
    for station,observed,body in db.execute('SELECT station,observed,payload FROM observations'):
        assert station in ('WSSL','WSSS') and observed==T
        assert json.loads(body)['qnh_hpa']==1009
    assert db.execute('SELECT count(*) FROM observations').fetchone()==(2,)


@pytest.mark.parametrize('source,unit,value',[('wind-speed','knots',0),('wind-direction','degrees',359)])
def test_preserve_wind_time_and_missing(db,source,unit,value):
    meta=dict(id='S1',location=dict(latitude=1.3,longitude=103.8))
    payload=dict(code=0,data=dict(readingUnit=unit,stations=[meta],readings=[
        dict(timestamp=L,data=[dict(stationId='S1',value=value),dict(stationId='S2',value=None)])]))
    with patch.multiple(o,_started=True,_pending=queue.Queue(1)):
        o.capture_wind('https://example.invalid/'+source,payload)
        o.archive(db,*o._pending.get_nowait())
    observed,body=db.execute('SELECT observed,payload FROM observations').fetchone()
    assert observed==T and json.loads(body)['value']==value
    assert json.loads(body)['unit']==unit


def test_failure_and_bad_data(db,monkeypatch):
    def timeout(_):
        raise TimeoutError('timeout')
    monkeypatch.setattr(o,'fetch',timeout)
    o.collect(db,'pressure')
    o.archive(db,'lightning',T,flash([dict(type='C',datetime='invalid')]))
    assert db.execute('SELECT count(*) FROM observations').fetchone()==(0,)
    assert o.status(db)['pressure']['successes']==0
    assert o.status(db)['lightning']['attempts']==1
    assert o.status(db)['lightning']['last_success_utc'] is None
