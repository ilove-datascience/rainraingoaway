"""Exercise the real synchronous bot input path without Telegram or a database."""
import ast
from datetime import datetime
import os
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch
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
