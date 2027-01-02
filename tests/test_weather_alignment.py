from datetime import datetime, timedelta
import json
import hashlib
from unittest.mock import Mock

from scraping import gov_api as g
from scraping.recover_weather import repair

T = datetime(2026, 12, 28, 23, 30, tzinfo=g.SINGAPORE_TZ)


def batch(minutes, value=1):
    return dict(stations=[dict(id='S1', name='test', location=dict(latitude=1.31, longitude=103.8))],
                readings=[dict(timestamp=(T-timedelta(minutes=minutes)).isoformat(),
                               data=[dict(stationId='S1', value=value)])])


def setup_feed(monkeypatch, offsets, fallback):
    get = Mock(side_effect=[dict(data=batch(x)) for x in offsets+fallback])
    monkeypatch.setattr(g, '_get_json_with_retry', get)
    return get


def test_exact_requery(monkeypatch):
    get = setup_feed(monkeypatch,[1,2,1,1],[2])
    df = g.fetch_once(T)
    assert get.call_count == 5
    assert all(c.kwargs['params']['date']=='2026-12-28T23:28:00' for c in get.call_args_list[4:])
    assert df.timestamp.iloc[0] == T-timedelta(minutes=2)
    assert df.wind_speed_offset_seconds.iloc[0] == df.wind_dir_offset_seconds.iloc[0] == 60
    assert g.usable_weather(df,T)


def test_normal_data_unchanged(monkeypatch):
    get = setup_feed(monkeypatch,[2,2,1,1],[])
    df = g.fetch_once(T)
    assert get.call_count == 4 and df.wind_dir_offset_seconds.iloc[0] == 60


def test_failed_alignment_preserves_missing(monkeypatch):
    get = setup_feed(monkeypatch,[1,2,1,1],[3])
    assert not g.usable_weather(g.fetch_once(T),T)
    assert get.call_count == 5
    get = setup_feed(monkeypatch,[1,11,1,1],[])
    assert not g.usable_weather(g.fetch_once(T),T)
    assert get.call_count == 4


def test_future_wind_excluded(monkeypatch):
    setup_feed(monkeypatch,[0,0,-1,0],[-1])
    assert not g.usable_weather(g.fetch_once(T),T)


def test_repair_no_overwrite_and_provenance(monkeypatch,tmp_path):
    setup_feed(monkeypatch,[1,1,1,1],[])
    df = g.fetch_once(T)
    fetch = Mock(return_value=df)
    assert repair(T,tmp_path,fetch=fetch)=='recovered'
    path = tmp_path/'weather_202612282330.csv'
    receipt = json.loads(next((tmp_path/'recovery').glob('*.json')).read_text())
    assert receipt['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt['purpose']=='historical_only'
    assert repair(T,tmp_path,fetch=fetch)=='existing'
    fetch.assert_called_once_with(T)


def test_timeout_keeps_original_readings(monkeypatch):
    feeds = [batch(1), batch(2), batch(1), batch(1)]
    monkeypatch.setattr(g, '_get_json_with_retry', Mock(side_effect=g.requests.Timeout()))
    assert g._align_feeds(feeds, T) is feeds


def test_requery_only_outside_wind_tolerance(monkeypatch):
    get = setup_feed(monkeypatch,[2,2,5,3],[5,5])
    df = g.fetch_once(T)
    assert [call.args[0] for call in get.call_args_list[4:]] == [g.URL_humidity,g.URL_TEMP]
    assert df.wind_speed_offset_seconds.iloc[0] == 120
    assert df.wind_dir_offset_seconds.iloc[0] == 0


def test_alignment_retries_rate_limit(monkeypatch):
    monkeypatch.setattr(g,'_get_api_key',lambda: 'test')
    ok = Mock(status_code=200)
    ok.json.return_value = dict(data=batch(2))
    limited = Mock(status_code=429,headers={'Retry-After':'2'})
    request = Mock(side_effect=[limited,ok])
    monkeypatch.setattr(g.requests,'get',request)
    sleep = Mock()
    monkeypatch.setattr(g.time,'sleep',sleep)
    result = g._align_feeds([batch(1),batch(2),batch(1),batch(1)],T)
    assert request.call_count == 2
    sleep.assert_called_once_with(2)
    assert result[0] == batch(2)
