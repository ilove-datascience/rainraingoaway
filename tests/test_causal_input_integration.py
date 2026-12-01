"""Exercise the real synchronous bot input path without Telegram or a database."""
import ast
import hashlib
import io
import itertools
import json
import logging
from datetime import datetime
import os
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
import runtime_timing as timing
from data_processing import causal_cache
from data_processing import data_loading
from data_processing.pngtojson import png_to_xy_intensity, points_to_intensity_grid


@pytest.fixture
def inputs(tmp_path):
    radar = tmp_path/'radar'; weather = tmp_path/'weather'
    radar.mkdir(); weather.mkdir()
    ticks = ['202611151200', '202611151205', '202611151210']
    for tick in ticks:
        Image.new('RGBA', (4,4), (0,255,255,255)).save(radar/f'{tick}.png')
    def csv(tick, temperature, observation=None):
        observation = observation or datetime.strptime(tick, '%Y%m%d%H%M').isoformat()+'+08:00'
        path = weather/f'weather_{tick}.csv'
        path.write_text('timestamp,longitude,latitude,humidity,temperature,wind_dir,wind_speed\n'
                        f'{observation},103.8,1.3,80,{temperature},90,5\n')
        return path
    def cached(*args, **kwargs):
        return data_loading.build_and_cache_frame(*args, **kwargs, cache_dir=tmp_path/'cache')
    source = Path(__file__).resolve().parents[1]/'src/telegram_code/methods.py'
    names = {'apply_normalization', '_find_usable_env_path', 'build_multimodal_input'}
    nodes = [n for n in ast.parse(source.read_text(encoding='utf-8')).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(np=np, torch=torch, os=os, ENV_FOLDER=weather, ENV_TICK_TOLERANCE_MINUTES=15,
                     SEQUENCE_LENGTH=3, ZSCORE_CHANNELS=[1,2,3,4], CH_DIST=6,
                     build_and_cache_frame=cached, png_to_xy_intensity=png_to_xy_intensity,
                     points_to_intensity_grid=points_to_intensity_grid,
                     remove_small_echoes=data_loading.remove_small_echoes)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['build_multimodal_input'], radar, ticks, csv


def test_actual_input_orders_frames_and_invalidates_replaced_weather(inputs):
    build, radar, ticks, csv = inputs
    for tick, value in zip(ticks, [25,26,27]):
        csv(tick, value)
    first = build(list(reversed(ticks)), radar)
    assert first.shape == (1,3,7,4,4)
    np.testing.assert_array_equal(first[0,:,1,0,0], [25,26,27])
    csv(ticks[1], 29)
    changed = build(ticks, radar)
    np.testing.assert_array_equal(changed[0,:,1,0,0], [25,29,27])


def test_cache_write_failure_uses_finite_causal_inline_fallback(inputs, monkeypatch):
    build, radar, ticks, csv = inputs
    for tick in ticks:
        csv(tick, 'inf')
    csv('202611151155', 25)
    def unavailable(*args, **kwargs):
        raise PermissionError('Test cache is unavailable')
    monkeypatch.setattr(data_loading, '_write_cache', unavailable)
    actual = build(ticks, radar)
    assert torch.isfinite(actual).all()
    np.testing.assert_array_equal(actual[0,:,1,0,0], [25,25,25])


def test_only_future_observations_prevent_model_input(inputs):
    build, radar, ticks, csv = inputs
    for tick in ticks:
        csv(tick, 30, observation='2026-11-15T12:15:00+08:00')
    with pytest.raises(ValueError, match='Missing/incomplete env data'):
        build(ticks, radar)


def frame_records(caplog):
    rows = [json.loads(r.getMessage().split('RAIN_TIMING ', 1)[1])
            for r in caplog.records if r.name == 'rain_timing']
    return [r for r in rows if r['event'] == 'frame_selected']


def test_inline_snapshot_matches_previous_path_cache_and_normalization(inputs, monkeypatch, caplog):
    build, radar, ticks, csv = inputs
    for tick, value in zip(ticks, (25, 28, 31)):
        csv(tick, value)
        image = Image.new('RGBA', (4, 4), (0, 0, 0, 0))
        image.putpixel((0, 0), (64, 255, 253, 255))  # tiny weak echo
        image.putpixel((3, 3), (249, 40, 42, 255))   # retained strong echo
        image.save(radar / f'{tick}.png')
    stats = {key: dict(mean=20, std=5) for key in ('temperature', 'humidity', 'wind_u', 'wind_v')}
    stats.update(distance=dict(scale=4), zscore_clip=4)
    cached = build(ticks, radar, stats)
    # Independent reproduction of the previous inline assembly, before snapshot changes.
    previous = []
    for tick in ticks:
        points = png_to_xy_intensity(radar/f'{tick}.png', include_zero=True)
        grid = data_loading.remove_small_echoes(np.asarray(points_to_intensity_grid(points), np.float32) / 100.0)
        _, env = data_loading.build_causal_env(tick, build.__globals__['ENV_FOLDER'], 4, 4)
        previous.append(np.concatenate([grid[None], env], axis=0))
    expected = build.__globals__['apply_normalization'](torch.from_numpy(np.stack(previous))[None], stats)
    monkeypatch.setitem(build.__globals__, 'build_and_cache_frame', lambda *a, **k: None)
    with caplog.at_level(logging.INFO), timing.attempt(int(ticks[-1])):
        inline = build(list(reversed(ticks)), radar, stats)
    assert torch.equal(inline, expected) and torch.equal(inline, cached)
    records = frame_records(caplog)
    assert len(records) == 3
    for record, tick in zip(records, ticks):
        assert record['path_kind'] == 'inline' and record['provenance_known']
        assert record['weather']['rows'] == 1
        assert record['weather_bounds_origin'] == 'captured_source'
        assert record['sources']['radar']['sha256'] == causal_cache.identity(radar/f'{tick}.png')['sha256']
        assert record['sources']['weather']['sha256'] == causal_cache.identity(build.__globals__['ENV_FOLDER']/f'weather_{tick}.csv')['sha256']


def test_inline_replacement_after_capture_keeps_consumed_identity(inputs, monkeypatch, caplog):
    build, radar, ticks, csv = inputs
    tick = ticks[0]
    weather = csv(tick, 25)
    radar_path = radar/f'{tick}.png'
    expected_sources = causal_cache.sources(radar_path, weather)
    expected = data_loading.build_inline_frame(tick, radar_path, weather.parent)
    original = causal_cache.snapshot
    def replace_after_capture(path):
        data, identity = original(path)
        if Path(path) == radar_path:
            Image.new('RGBA', (4, 4), (0, 0, 0, 0)).save(path)
        if Path(path) == weather:
            csv(tick, 35)
        return data, identity
    monkeypatch.setattr(causal_cache, 'snapshot', replace_after_capture)
    with caplog.at_level(logging.INFO), timing.attempt(int(tick)):
        actual = data_loading.build_inline_frame(tick, radar_path, weather.parent)
    np.testing.assert_array_equal(actual, expected)
    record = frame_records(caplog)[0]
    for kind in ('radar', 'weather'):
        assert record['sources'][kind]['sha256'] == expected_sources[kind]['sha256']
        assert record['sources'][kind]['sha256'] != causal_cache.identity(radar_path if kind == 'radar' else weather)['sha256']
    buffer = io.BytesIO(); np.save(buffer, actual, allow_pickle=False)
    assert record['array_sha256'] == hashlib.sha256(buffer.getvalue()).hexdigest()


@pytest.mark.parametrize('invalid', ['missing', 'malformed', 'missing_columns', 'future', 'infinite', 'nan'])
def test_inline_skips_unusable_weather_and_reports_selected_older_source(inputs, caplog, invalid):
    build, radar, ticks, csv = inputs
    tick = ticks[0]
    if invalid == 'malformed':
        csv(tick, 30).write_text('not,a,weather,file\n')
    elif invalid == 'missing_columns':
        csv(tick, 30).write_text('timestamp,temperature\n2026-11-15T12:00:00+08:00,30\n')
    elif invalid == 'future':
        csv(tick, 30, observation='2026-11-15T12:05:00+08:00')
    elif invalid != 'missing':
        csv(tick, 'inf' if invalid == 'infinite' else 'NaN')
    older = csv('202611151155', 25)
    with caplog.at_level(logging.INFO), timing.attempt(int(tick)):
        actual = data_loading.build_inline_frame(tick, radar/f'{tick}.png', older.parent)
    np.testing.assert_array_equal(actual[1], np.full((4,4), 25, np.float32))
    record = frame_records(caplog)[0]
    assert record['sources']['weather']['sha256'] == causal_cache.identity(older)['sha256']
    assert record['weather']['latest'] == '2026-11-15T03:55:00+00:00'


def test_inline_missing_or_too_old_weather_never_emits_selected_frame(inputs, caplog):
    build, radar, ticks, csv = inputs
    old = csv('202611151140', 25)
    with caplog.at_level(logging.INFO), timing.attempt(int(ticks[0])):
        with pytest.raises(ValueError, match='Missing/incomplete env data'):
            data_loading.build_inline_frame(ticks[0], radar/f'{ticks[0]}.png', old.parent)
    assert not frame_records(caplog)


@pytest.mark.parametrize('path_kind', ['inline', 'cache', 'legacy_cache'])
def test_actual_frame_evidence_reconciles_and_missing_bounds_fail_report(inputs, monkeypatch, caplog, tmp_path, path_kind):
    from timing_report import read_logs
    build, radar, ticks, csv = inputs
    for tick in ticks:
        csv(tick, 'inf')
    csv('202611151155', 25)
    if path_kind == 'inline':
        monkeypatch.setitem(build.__globals__, 'build_and_cache_frame', lambda *a, **k: None)
    else:
        build(ticks, radar)
        if path_kind == 'legacy_cache':
            for path in (tmp_path/'cache').glob('*.json'):
                meta = json.loads(path.read_text()); meta.pop('weather_observation_bounds')
                path.write_text(json.dumps(meta))
    monkeypatch.setattr(timing, '_started', False)
    monkeypatch.setattr(timing, '_sequence', itertools.count())
    monkeypatch.setattr(timing, '_session', 'synthetic-input-check')
    caplog.clear()
    with caplog.at_level(logging.INFO):
        timing.event('queue_visible', tick=int(ticks[-1]))
        with timing.attempt(int(ticks[-1])):
            timing.event('worker_started', checkpoint=dict(stable=True, sha256='f'*64))
            build(ticks, radar)
            timing.event('forecast_ready', total_seconds=1.)
            timing.finish(int(ticks[-1]), 'usable')
        timing.event('session_end')
    lines = [r.getMessage() for r in caplog.records if r.name == 'rain_timing']
    path = tmp_path/'timing.log'; path.write_text('\n'.join(lines))
    result = read_logs([path])
    assert result['evidence_complete'], result['issues']
    assert result['usable_with_complete_provenance'] == 1
    assert not result['live_qualified']
    # Valid source identity alone cannot replace absent weather-age evidence.
    broken = []
    for line in lines:
        row = json.loads(line.split('RAIN_TIMING ', 1)[1])
        if row['event'] == 'frame_selected':
            row['weather'] = None
        broken.append('RAIN_TIMING ' + json.dumps(row))
    path.write_text('\n'.join(broken))
    result = read_logs([path])
    assert not result['evidence_complete']
    assert 'Incomplete usable-forecast provenance' in result['issues']


def test_inline_logging_failure_preserves_tensor(inputs, monkeypatch):
    build, radar, ticks, csv = inputs
    path = csv(ticks[0], 25)
    expected = data_loading.build_inline_frame(ticks[0], radar/f'{ticks[0]}.png', path.parent)
    def unavailable(*args, **kwargs):
        raise OSError('log unavailable')
    monkeypatch.setattr(logging.getLogger('rain_timing'), 'info', unavailable)
    with timing.attempt(int(ticks[0])):
        actual = data_loading.build_inline_frame(ticks[0], radar/f'{ticks[0]}.png', path.parent)
    np.testing.assert_array_equal(actual, expected)
