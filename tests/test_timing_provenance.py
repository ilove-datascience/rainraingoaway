from datetime import datetime
import itertools
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import runtime_timing as timing
from data_processing import causal_cache
from data_processing import data_loading


def logged(caplog,event):
    rows=[json.loads(r.getMessage().split('RAIN_TIMING ',1)[1]) for r in caplog.records if r.name=='rain_timing']
    return [r for r in rows if r['event']==event]


def test_consumed_weather_bounds_cache_and_rebuild_keep_array_exact(tmp_path,caplog):
    radar=tmp_path/'202611151200.png';radar.write_bytes(b'radar')
    weather=tmp_path/'weather_202611151200.csv'
    weather.write_text('timestamp,longitude,latitude,humidity,temperature,wind_dir,wind_speed\n'
        '2026-11-15T11:55:00+08:00,103.8,1.3,80,30,90,5\n'
        '2026-11-15T12:05:00+08:00,103.8,1.3,80,31,90,5\n'
        '2026-11-15T11:50:00+08:00,103.8,1.3,80,inf,90,5\n')
    cache=tmp_path/'c.npy';meta=tmp_path/'c.json'
    with caplog.at_level(logging.INFO),timing.attempt(202611151200):
        env=data_loading.build_env_data(weather,height=2,width=2,as_of=datetime(2026,11,15,12))
        array=np.concatenate([np.ones((1,2,2),np.float32),env],axis=0).astype(np.float32)
        causal_cache.write(cache,meta,radar,weather,array,'decoder','cleaning')
        actual=causal_cache.read(cache,meta,radar,weather,'decoder','cleaning')
    np.testing.assert_array_equal(actual,array)
    records=logged(caplog,'frame_selected')
    assert [r['path_kind'] for r in records]==['rebuild','cache']
    assert records[0]['weather']==records[1]['weather']==dict(earliest='2026-11-15T03:55:00+00:00',latest='2026-11-15T03:55:00+00:00',rows=1)
    assert records[1]['sources']['weather']['sha256']==causal_cache.identity(weather)['sha256']
    assert 'path' not in records[1]['sources']['weather']


def test_source_replacement_does_not_emit_verified_frame(tmp_path,monkeypatch,caplog):
    radar=tmp_path/'202611151200.png';weather=tmp_path/'w.csv'
    radar.write_bytes(b'r');weather.write_bytes(b'first')
    cache=tmp_path/'c.npy';meta=tmp_path/'c.json'
    causal_cache.write(cache,meta,radar,weather,np.ones((7,2,2),np.float32),'d','c')
    original=Path.read_bytes
    def changed(path):
        result=original(path)
        if path==cache:weather.write_bytes(b'replaced')
        return result
    monkeypatch.setattr(Path,'read_bytes',changed)
    with caplog.at_level(logging.INFO),timing.attempt(202611151200):
        assert causal_cache.read(cache,meta,radar,weather,'d','c') is None
    assert not logged(caplog,'frame_selected')


def test_inline_is_explicitly_unknown(caplog):
    with caplog.at_level(logging.INFO),timing.attempt(202611151200):timing.frame_selected('inline',tick='202611151200')
    r=logged(caplog,'frame_selected')[0]
    assert not r['provenance_known'] and not r['sources']


def test_logging_drop_consumes_sequence_and_checkpoint_change_is_unknown(tmp_path,monkeypatch,caplog):
    monkeypatch.setattr(timing,'_started',False);monkeypatch.setattr(timing,'_sequence',itertools.count())
    with caplog.at_level(logging.INFO):
        timing.event('test_before')
        original=logging.getLogger('rain_timing').info
        monkeypatch.setattr(logging.getLogger('rain_timing'),'info',lambda *a,**k:(_ for _ in ()).throw(OSError()))
        timing.event('test_lost')
        monkeypatch.setattr(logging.getLogger('rain_timing'),'info',original)
        timing.event('test_after')
    assert logged(caplog,'test_after')[0]['seq']-logged(caplog,'test_before')[0]['seq']==2
    path=tmp_path/'checkpoint';path.write_bytes(b'a');before=timing.checkpoint_snapshot(path);path.write_bytes(b'b')
    from types import SimpleNamespace
    model=SimpleNamespace();timing.checkpoint_loaded(model,path,before)
    assert model._rain_timing_checkpoint['sha256'] is None


def legacy_cache(tmp_path):
    radar = tmp_path/'202611151200.png'; radar.write_bytes(b'radar')
    weather = tmp_path/'weather_202611151200.csv'
    weather.write_text('timestamp,longitude,latitude,humidity,temperature,wind_dir,wind_speed\n'
        '2026-11-15T11:55:00+08:00,103.8,1.3,80,30,90,5\n'
        '2026-11-15T11:50:00+08:00,103.8,1.3,80,29,90,5\n'
        '2026-11-15T12:05:00+08:00,103.8,1.3,80,31,90,5\n'
        '2026-11-15T11:40:00+08:00,103.8,1.3,80,inf,90,5\n')
    env = data_loading.build_env_data(weather, height=2, width=2, as_of=datetime(2026,11,15,12))
    array = np.concatenate([np.ones((1,2,2), np.float32), env])
    cache = tmp_path/'c.npy'; meta = tmp_path/'c.json'
    causal_cache.write(cache, meta, radar, weather, array, 'd', 'c')
    data = json.loads(meta.read_text()); data.pop('weather_observation_bounds')
    meta.write_text(json.dumps(data))
    return radar, weather, cache, meta, array


def test_old_cache_recovers_only_matching_selected_rows_without_writes(tmp_path, caplog):
    radar, weather, cache, meta, array = legacy_cache(tmp_path)
    before = {p: p.read_bytes() for p in (radar, weather, cache, meta)}
    with caplog.at_level(logging.INFO), timing.attempt(202611151200):
        actual = causal_cache.read(cache, meta, radar, weather, 'd', 'c')
    np.testing.assert_array_equal(actual, array)
    assert before == {p: p.read_bytes() for p in before}
    record = logged(caplog, 'frame_selected')[0]
    assert record['weather_bounds_origin'] == 'reconstructed_matching_source'
    assert record['weather'] == dict(earliest='2026-11-15T03:50:00+00:00',
                                    latest='2026-11-15T03:55:00+00:00', rows=2)


def test_old_cache_recovery_rejects_source_replacement(tmp_path, monkeypatch, caplog):
    radar, weather, cache, meta, array = legacy_cache(tmp_path)
    original = causal_cache.snapshot
    def replace(path):
        captured = original(path)
        weather.write_text('replacement')
        return captured
    monkeypatch.setattr(causal_cache, 'snapshot', replace)
    with caplog.at_level(logging.INFO), timing.attempt(202611151200):
        assert causal_cache.read(cache, meta, radar, weather, 'd', 'c') is None
    assert not logged(caplog, 'frame_selected')


@pytest.mark.parametrize('data', ['bad csv', 'timestamp,temperature\n2026-11-15T11:55:00+08:00,30\n'])
def test_old_cache_unrecoverable_bounds_stay_unknown_without_losing_array(tmp_path, caplog, data):
    radar, weather, cache, meta, array = legacy_cache(tmp_path)
    weather.write_text(data)
    metadata = json.loads(meta.read_text())
    metadata['sources'] = causal_cache.sources(radar, weather)
    meta.write_text(json.dumps(metadata))
    with caplog.at_level(logging.INFO), timing.attempt(202611151200):
        actual = causal_cache.read(cache, meta, radar, weather, 'd', 'c')
    np.testing.assert_array_equal(actual, array)
    assert logged(caplog, 'frame_selected')[0]['weather'] is None


def test_old_cache_diagnostic_parser_failure_preserves_verified_array(tmp_path, monkeypatch, caplog):
    radar, weather, cache, meta, array = legacy_cache(tmp_path)
    def unavailable(*args, **kwargs):
        raise RuntimeError('diagnostic parser failure')
    monkeypatch.setattr(pd, 'read_csv', unavailable)
    with caplog.at_level(logging.INFO), timing.attempt(202611151200):
        actual = causal_cache.read(cache, meta, radar, weather, 'd', 'c')
    np.testing.assert_array_equal(actual, array)
    assert logged(caplog, 'frame_selected')[0]['weather'] is None
