"""Content-identified frame caches; mixed generations fail closed."""
import hashlib
import io
import json
import os
from pathlib import Path
import uuid
import numpy as np

VERSION = 'causal_weather_content_v1'

def identity(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def snapshot(path):
    """Hash the same immutable bytes that the caller will decode."""
    path = Path(path).resolve()
    data = path.read_bytes()
    return data, {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()}


def recover_weather_bounds(meta, weather, tick):
    """Enrich legacy diagnostics only; never rewrite or invalidate a usable cache."""
    if meta.get('weather_observation_bounds') is not None:
        return meta
    try:
        from datetime import datetime
        import pandas as pd
        from data_processing.data_loading import _select_env_rows
        from runtime_timing import observation_bounds
        data, source = snapshot(weather)
        if source != meta['sources']['weather']:
            return meta
        _, times = _select_env_rows(pd.read_csv(io.BytesIO(data)), datetime.strptime(tick, '%Y%m%d%H%M'))
        bounds = observation_bounds(times) if times is not None else None
        if bounds:
            return dict(meta, weather_observation_bounds=bounds,
                        weather_bounds_origin='reconstructed_matching_source')
    except Exception:
        # Optional diagnostic recovery must not make a verified array unusable.
        pass
    return meta


def sources(radar, weather):
    return {'radar': identity(radar), 'weather': identity(weather)}

def valid(array):
    return (isinstance(array, np.ndarray) and array.ndim == 3
            and array.shape[0] == 7 and min(array.shape[1:]) > 0
            and array.dtype == np.float32 and np.isfinite(array).all())

def read(cache, metadata, radar, weather, decoder, cleaning):
    try:
        meta = json.loads(Path(metadata).read_text(encoding='utf-8'))
        if not isinstance(meta, dict):
            return None
        if (meta.get('cache_version') != VERSION or meta.get('decoder_version') != decoder
                or meta.get('radar_cleaning_version') != cleaning
                or meta.get('sources') != sources(radar, weather)):
            return None
        data = Path(cache).read_bytes()
        if hashlib.sha256(data).hexdigest() != meta['array_sha256']:
            return None
        array = np.load(io.BytesIO(data), allow_pickle=False)
        if not valid(array) or list(array.shape) != meta['shape']:
            if hasattr(array, 'close'):
                array.close()
            return None
        meta = recover_weather_bounds(meta, weather, Path(radar).stem)
        # A scraper can replace a source while the cached array is being read.
        if meta['sources'] != sources(radar, weather):
            return None
        from runtime_timing import frame_selected
        frame_selected('cache', meta, tick=Path(radar).stem)
        return array
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None

def write(cache, metadata, radar, weather, array, decoder, cleaning, expected=None):
    if not valid(array):
        raise ValueError('Invalid multimodal frame')
    current = sources(radar, weather)
    if expected is not None and current != expected:
        raise ValueError('Source changed during frame construction')
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    data = buffer.getvalue()
    meta = dict(cache_version=VERSION, decoder_version=decoder, radar_cleaning_version=cleaning,
                sources=current, array_sha256=hashlib.sha256(data).hexdigest(),
                shape=list(array.shape), dtype=str(array.dtype))
    from runtime_timing import weather_metadata, frame_selected
    meta['weather_observation_bounds'] = weather_metadata(weather)
    cache, metadata = Path(cache), Path(metadata)
    cache.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    first = cache.with_name(cache.name + '.' + token + '.tmp')
    second = metadata.with_name(metadata.name + '.' + token + '.tmp')
    try:
        first.write_bytes(data)
        second.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        # Each replacement is atomic; the checksum detects an interleaved pair.
        os.replace(first, cache)
        os.replace(second, metadata)
        frame_selected('rebuild', meta, tick=Path(radar).stem)
    finally:
        first.unlink(missing_ok=True)
        second.unlink(missing_ok=True)
