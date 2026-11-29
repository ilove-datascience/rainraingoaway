from datetime import datetime
from pathlib import Path
import json
import numpy as np
from data_processing import data_loading as module


def test_changed_source_invalidates_cache_even_with_same_mtime(tmp_path):
    import os
    radar=tmp_path/'radar.png';env=tmp_path/'weather.csv'
    radar.write_bytes(b'radar');env.write_bytes(b'old')
    array=np.ones((7,2,2),np.float32)
    cache=tmp_path/'frame.npy';meta=tmp_path/'frame.json'
    module._write_cache(cache,meta,radar,env,array)
    np.testing.assert_array_equal(module._read_cache(cache,meta,radar,env),array)
    stamp=env.stat();env.write_bytes(b'new');os.utime(env,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
    assert module._read_cache(cache,meta,radar,env) is None


def test_weather_filename_fallback_never_uses_future(tmp_path):
    (tmp_path/'weather_202611151205.csv').write_text('future')
    assert module._find_env_csv(202611151200,tmp_path) is None


def test_live_builder_filters_future_rows_and_falls_back(tmp_path,monkeypatch):
    radar=tmp_path/'radar';env=tmp_path/'env';radar.mkdir();env.mkdir()
    (radar/'202611151200.png').write_bytes(b'png')
    (env/'weather_202611151200.csv').write_text('bad')
    (env/'weather_202611151155.csv').write_text('usable')
    monkeypatch.setattr(module,'decode_png',lambda *args:np.ones((2,2),np.float32))
    calls=[]
    def build(path,**kwargs):
        calls.append((Path(path).name,kwargs.get('as_of')))
        return None if Path(path).stem.endswith('1200') else np.zeros((6,2,2),np.float32)
    monkeypatch.setattr(module,'build_env_data',build)
    result=module.build_and_cache_frame(202611151200,folder_path_radar=radar,
        folder_path_env=env,cache_dir=tmp_path/'cache',verbose=False)
    assert result is not None
    assert calls==[('weather_202611151200.csv',datetime(2026,11,15,12)),
                   ('weather_202611151155.csv',datetime(2026,11,15,12))]


def test_truncated_or_mixed_cache_pair_is_rebuilt(tmp_path):
    radar=tmp_path/'radar';env=tmp_path/'env';radar.write_bytes(b'r');env.write_bytes(b'e')
    cache=tmp_path/'frame.npy';meta=tmp_path/'frame.json'
    module._write_cache(cache,meta,radar,env,np.ones((7,2,2),np.float32))
    np.save(cache,np.zeros((7,2,2),np.float32))
    assert module._read_cache(cache,meta,radar,env) is None


def test_source_mutation_while_building_is_not_cached(tmp_path):
    from data_processing.causal_cache import sources
    import pytest
    radar=tmp_path/'r';weather=tmp_path/'w';radar.write_bytes(b'r');weather.write_bytes(b'first')
    before=sources(radar,weather);weather.write_bytes(b'second')
    with pytest.raises(ValueError,match='Source changed'):
        module._write_cache(tmp_path/'c.npy',tmp_path/'c.json',radar,weather,
            np.ones((7,2,2),np.float32),expected=before)
    assert not (tmp_path/'c.npy').exists()


def test_actual_weather_rows_obey_frame_timestamp(tmp_path):
    from data_processing.data_loading import build_causal_env
    path=tmp_path/'weather_202611151200.csv'
    header='timestamp,longitude,latitude,humidity,temperature,wind_dir,wind_speed\n'
    path.write_text(header+'2026-11-15T12:05:00+08:00,103.8,1.3,80,30,90,5\n')
    assert build_causal_env(202611151200,tmp_path,2,2)==(None,None)
    path.write_text(header+'2026-11-15T12:00:00+08:00,103.8,1.3,80,30,90,5\n')
    selected,frame=build_causal_env(202611151200,tmp_path,2,2)
    assert selected==path and frame.shape==(6,2,2)


def test_cache_read_rejects_source_change_during_array_read(tmp_path, monkeypatch):
    radar = tmp_path/'radar'; weather = tmp_path/'weather'
    radar.write_bytes(b'r'); weather.write_bytes(b'old')
    cache = tmp_path/'frame.npy'; meta = tmp_path/'frame.json'
    module._write_cache(cache, meta, radar, weather, np.ones((7,2,2), np.float32))
    original = Path.read_bytes
    def read(path):
        data = original(path)
        if path == cache:
            weather.write_bytes(b'new')
        return data
    monkeypatch.setattr(Path, 'read_bytes', read)
    assert module._read_cache(cache, meta, radar, weather) is None


def test_uncached_fallback_rejects_nonfinite_weather(tmp_path):
    from data_processing.data_loading import build_causal_env
    header = 'timestamp,longitude,latitude,humidity,temperature,wind_dir,wind_speed\n'
    (tmp_path/'weather_202611151200.csv').write_text(
        header+'2026-11-15T12:00:00+08:00,103.8,1.3,80,inf,90,5\n')
    (tmp_path/'weather_202611151155.csv').write_text(
        header+'2026-11-15T11:55:00+08:00,103.8,1.3,80,30,90,5\n')
    selected, frame = build_causal_env(202611151200, tmp_path, 2, 2)
    assert selected.name == 'weather_202611151155.csv'
    assert np.isfinite(frame).all()
