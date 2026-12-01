SEED = 67
import json
import io
import os
import threading
import torch 
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np 
from pathlib import Path
import sys
from scipy.ndimage import label

RADAR_CLEANING_VERSION = "connected_components_v1_min4_strong010"
RADAR_RAIN_THRESHOLD = 0.01
RADAR_MIN_PIXELS = 4
RADAR_STRONG_THRESHOLD = 0.10
ENV_TICK_TOLERANCE_MINUTES = 15

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from data_processing.pngtojson import points_to_intensity_grid, png_to_xy_intensity
    from masking import lat_long_to_pixel
else:
    from .pngtojson import points_to_intensity_grid, png_to_xy_intensity
    from masking import lat_long_to_pixel

from data_processing.radar_codec import LEGACY, decode_png, validate_version


def remove_small_echoes(
    radar,
    rain_threshold=RADAR_RAIN_THRESHOLD,
    min_pixels=RADAR_MIN_PIXELS,
    strong_threshold=RADAR_STRONG_THRESHOLD,
):
    """Remove tiny weak 8-connected radar components while preserving intensities."""
    radar = np.asarray(radar, dtype=np.float32)
    if radar.ndim != 2:
        raise ValueError(f"radar must be 2D, got shape {radar.shape}")
    if min_pixels < 1:
        raise ValueError("min_pixels must be at least 1")

    rain_mask = radar > rain_threshold
    structure = np.ones((3, 3), dtype=np.uint8)
    component_labels, component_count = label(rain_mask, structure=structure)
    keep_mask = np.zeros_like(rain_mask, dtype=bool)

    for component_id in range(1, component_count + 1):
        component = component_labels == component_id
        if component.sum() >= min_pixels or radar[component].max() >= strong_threshold:
            keep_mask |= component

    cleaned = radar.copy()
    cleaned[~keep_mask] = 0.0
    return cleaned

def load_data(folder_path, total):
    # Load the data from the specified folder
    data = dict()
    count = 0 
    for file_name in os.listdir(folder_path):
        
        if file_name.endswith('.png'):
            
            if total is not None and count >= total:
                break
            
            intensity_points = png_to_xy_intensity(os.path.join(folder_path, file_name),include_zero=True)
            #intensity_points = png_to_xy_binary(os.path.join(folder_path, file_name),include_zero=True)
            intensity_grid = points_to_intensity_grid(intensity_points )
            intensity_df = pd.DataFrame(intensity_grid)
            intensity_df = pd.DataFrame(remove_small_echoes(intensity_df.values / 100.0))
            data[file_name] = intensity_df
            count += 1
    print(f"Loaded {count} images.")
    
    return data

def load_specific_data(file_names:list, folder_path):
    data = list()
    count = 0 
    existing_files = set(os.listdir(folder_path))
    for file_name in sorted(file_names):

        png_name = f"{file_name}.png"
        if png_name in existing_files:

            intensity_points = png_to_xy_intensity(os.path.join(folder_path, png_name),include_zero=True)
            #intensity_points = png_to_xy_binary(os.path.join(folder_path, file_name),include_zero=True)
            intensity_grid = points_to_intensity_grid(intensity_points )
            intensity_df = pd.DataFrame(intensity_grid)
            intensity_df = pd.DataFrame(remove_small_echoes(intensity_df.values / 100.0))
            data.append(intensity_df)
            count += 1
    print(f"Loaded {count} images.")
    
    return data

#prev_key = first_key
def create_samples(data, list_length=10, min_list_length = 7, num_target_steps=1, stride=None):
    """Group consecutive 5-minute frames into (inputs, targets) samples.

    `num_target_steps` controls how many trailing frames are split off as the
    target instead of just one (multi-step/direct forecasting). Input length
    is unaffected by this — only the target grows. With num_target_steps=1
    this reproduces the original single-step behaviour exactly.
    """
    if list_length < 1 or num_target_steps < 1:
        raise ValueError("list_length and num_target_steps must be positive")

    group_size = list_length + num_target_steps
    stride = group_size if stride is None else stride
    if not isinstance(stride, int) or isinstance(stride, bool) or stride < 1:
        raise ValueError("stride must be a positive integer")
    keys = sorted(data.keys())
    if not keys:
        return [], []

    runs: list[list[torch.Tensor]] = []
    current_run: list[torch.Tensor] = []
    previous_time = None

    for key in keys:
        key_time = datetime.strptime(str(key).removesuffix(".png"), "%Y%m%d%H%M")
        if previous_time is not None and key_time - previous_time != timedelta(minutes=5):
            if current_run:
                runs.append(current_run)
            current_run = []

        current_run.append(torch.from_numpy(np.asarray(data[key])).float())
        previous_time = key_time

    if current_run:
        runs.append(current_run)

    inputs = []
    targets = []
    for run in runs:
        for start in range(0, len(run) - group_size + 1, stride):
            group = run[start:start + group_size]
            inputs.append(group[:list_length])
            if num_target_steps == 1:
                targets.append(group[-1])
            else:
                targets.append(group[-num_target_steps:])

    return inputs, targets


def chronological_frame_partitions(data):
    """Assign whole dates before windowing; no frame can cross partitions."""
    keys = sorted(data)
    days = sorted({str(key)[:8] for key in keys})
    first, second = int(len(days) * .75), int(len(days) * .90)
    if not 0 < first < second < len(days):
        raise ValueError("Need enough distinct dates for nonempty 75/15/10 partitions")
    boundaries = (days[first], days[second])
    partitions = {name: {} for name in ('train', 'validation', 'test')}
    for key in keys:
        day = str(key)[:8]
        name = 'train' if day < boundaries[0] else 'validation' if day < boundaries[1] else 'test'
        partitions[name][key] = data[key]
    return partitions
            
  
def _get_cache_paths(cache_dir, radar_name, decoder_version=LEGACY):
    validate_version(decoder_version)
    cache_dir = Path(cache_dir)
    if decoder_version != LEGACY:
        cache_dir = cache_dir / decoder_version
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{radar_name}.npy"
    metadata_file = cache_dir / f"{radar_name}.json"
    return cache_dir, cache_file, metadata_file


def _read_cache(cache_file, metadata_file, radar_path, env_path, decoder_version=LEGACY):
    from data_processing.causal_cache import read
    return read(cache_file, metadata_file, radar_path, env_path, decoder_version, RADAR_CLEANING_VERSION)


def _write_cache(cache_file, metadata_file, radar_path, env_path, array, decoder_version=LEGACY, expected=None):
    from data_processing.causal_cache import write
    write(cache_file, metadata_file, radar_path, env_path, array, decoder_version, RADAR_CLEANING_VERSION, expected)


def _load_multimodal_frame(task):
    file_name, radar_dir, env_dir, verbose, log_lock, use_cache, cache_dir, decoder_version = task
    radar_name = file_name.replace('.png', '')
    env_file_name = f"weather_{radar_name}.csv"
    env_path = os.path.join(env_dir, env_file_name)

    if not os.path.exists(env_path):
        return None, 'missing_env', radar_name, env_file_name

    radar_path = os.path.join(radar_dir, file_name)

    try:
        if use_cache:
            cache_dir_path, cache_file, metadata_file = _get_cache_paths(cache_dir, radar_name, decoder_version)
            cached_array = _read_cache(cache_file, metadata_file, radar_path, env_path, decoder_version)
            if cached_array is not None:
                if verbose:
                    with log_lock:
                        print(f"loaded {file_name} from cache with shape {cached_array.shape}")
                return cached_array.astype(np.float32), 'ok', radar_name, env_file_name

        from data_processing.causal_cache import sources
        expected = sources(radar_path, env_path)
        radar_grid = remove_small_echoes(decode_png(radar_path, decoder_version))

        env_stack = build_env_data(
            env_path,
            verbose=False,
            height=radar_grid.shape[0],
            width=radar_grid.shape[1],
            as_of=datetime.strptime(radar_name, "%Y%m%d%H%M"),
        )
        if env_stack is None:
            return None, 'incomplete_env', radar_name, env_file_name

        radar_stack = radar_grid[np.newaxis, :, :]  # (1, H, W)
        combined_stack = np.concatenate([radar_stack, env_stack], axis=0).astype(np.float32)

        if use_cache:
            _write_cache(
                cache_dir_path / f"{radar_name}.npy",
                cache_dir_path / f"{radar_name}.json",
                radar_path,
                env_path,
                combined_stack,
                decoder_version, expected=expected,
            )

        if verbose:
            with log_lock:
                print(f"loaded {file_name} with shape {combined_stack.shape}")
        return combined_stack, 'ok', radar_name, env_file_name
    except Exception as exc:
        if verbose:
            with log_lock:
                print(f"Skipping {radar_name}: failed to load frame ({exc})")
        return None, 'error', radar_name, env_file_name


def causal_weather_paths(tick, folder_path_env, tolerance_minutes=ENV_TICK_TOLERANCE_MINUTES):
    """Prefer the frame timestamp, then earlier five-minute files only."""
    cutoff = datetime.strptime(str(tick), "%Y%m%d%H%M")
    return [Path(folder_path_env) / f"weather_{cutoff-timedelta(minutes=offset):%Y%m%d%H%M}.csv"
            for offset in range(0, tolerance_minutes+1, 5)]


def _find_env_csv(tick, folder_path_env, tolerance_minutes=ENV_TICK_TOLERANCE_MINUTES):
    return next((str(p) for p in causal_weather_paths(tick, folder_path_env, tolerance_minutes) if p.is_file()), None)


def build_causal_env(tick, folder_path_env, height, width, tolerance_minutes=ENV_TICK_TOLERANCE_MINUTES,
                     provenance=None):
    """Find complete observations no later than the radar frame timestamp."""
    cutoff = datetime.strptime(str(tick), "%Y%m%d%H%M")
    if provenance is not None:
        provenance.clear()
    for path in causal_weather_paths(tick, folder_path_env, tolerance_minutes):
        if not path.is_file():
            continue
        try:
            if provenance is None:
                env = build_env_data(path, verbose=False, height=height, width=width, as_of=cutoff)
            else:
                from data_processing.causal_cache import snapshot
                data, source = snapshot(path)
                details = {}
                env = build_env_data(path, verbose=False, height=height, width=width,
                                     as_of=cutoff, source_bytes=data, provenance=details)
        except (ValueError, OSError):
            continue
        if env is not None:
            if provenance is not None:
                provenance.update(sources={'weather': source}, **details)
            return path, env
    return None, None


def build_inline_frame(tick, radar_path, folder_path_env):
    """Use the existing inline decoder/selection with identities of consumed bytes."""
    from data_processing.causal_cache import snapshot
    from runtime_timing import frame_selected
    import hashlib
    radar_bytes, radar_source = snapshot(radar_path)
    points = png_to_xy_intensity(io.BytesIO(radar_bytes), include_zero=True)
    radar = remove_small_echoes(np.asarray(points_to_intensity_grid(points), dtype=np.float32) / 100.0)
    meta = {}
    _, env = build_causal_env(tick, folder_path_env, radar.shape[0], radar.shape[1], provenance=meta)
    if env is None:
        raise ValueError(f'Missing/incomplete env data for tick {tick}')
    combined = np.concatenate([radar[None], env], axis=0).astype(np.float32)
    meta['sources']['radar'] = radar_source
    buffer = io.BytesIO()
    np.save(buffer, combined, allow_pickle=False)
    meta.update(decoder_version=LEGACY, radar_cleaning_version=RADAR_CLEANING_VERSION,
                array_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                weather_bounds_origin='captured_source')
    frame_selected('inline', meta, tick=str(tick))
    return combined


def build_and_cache_frame(tick, img_name="70km", folder_path_radar=None,
                          folder_path_env=None, cache_dir=None, verbose=True, decoder_version=LEGACY):
    """Load a verified causal frame, or try older weather files within 15 minutes."""
    from data_processing.causal_cache import sources
    base = Path(__file__).resolve().parents[2]
    radar_dir = Path(folder_path_radar) if folder_path_radar is not None else base/'data'/img_name/'png'
    env_dir = Path(folder_path_env) if folder_path_env is not None else base/'data/environment'
    cache_dir = Path(cache_dir) if cache_dir is not None else base/'data/multimodal_cache'
    radar_path = radar_dir / f"{tick}.png"
    if not radar_path.is_file():
        return None
    _, cache, metadata = _get_cache_paths(cache_dir, str(tick), decoder_version)
    cutoff = datetime.strptime(str(tick), "%Y%m%d%H%M")
    for env_path in causal_weather_paths(tick, env_dir):
        if not env_path.is_file():
            continue
        try:
            cached = _read_cache(cache, metadata, radar_path, env_path, decoder_version)
            if cached is not None:
                return cached
            expected = sources(radar_path, env_path)
            # Read radar again on a fallback so its source identity matches.
            radar = remove_small_echoes(decode_png(radar_path, decoder_version))
            env = build_env_data(env_path, verbose=False, height=radar.shape[0],
                                 width=radar.shape[1], as_of=cutoff)
            if env is None:
                continue
            combined = np.concatenate([radar[None], env], axis=0).astype(np.float32)
            _write_cache(cache, metadata, radar_path, env_path, combined, decoder_version, expected=expected)
            return combined
        except (ValueError, OSError) as exc:
            if verbose:
                print(f"cache skip {tick}: {type(exc).__name__}")
    return None


def load_data_multimodal(folder_path_radar, folder_path_env, total=None, verbose=True, num_workers=None, use_cache=True, cache_dir=None, decoder_version=LEGACY):
    """Load multimodal radar frames and environmental channels in parallel when possible, with optional disk caching."""
    data = dict()
    skipped_missing_env = 0
    skipped_incomplete_env = 0
    skipped_error = 0

    radar_files = sorted(
        file_name for file_name in os.listdir(folder_path_radar) if file_name.endswith('.png')
    )
    if total is not None:
        radar_files = radar_files[:total]

    if num_workers is None:
        num_workers = min(8, max(1, os.cpu_count() or 1))
    num_workers = max(1, int(num_workers))

    if cache_dir is None:
        cache_dir = os.path.join(Path(folder_path_radar).resolve().parents[1], "data", "multimodal_cache")

    log_lock = threading.Lock()
    tasks = [
        (file_name, folder_path_radar, folder_path_env, verbose, log_lock, use_cache, cache_dir, decoder_version)
        for file_name in radar_files
    ]

    if num_workers == 1:
        results = [_load_multimodal_frame(task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(_load_multimodal_frame, tasks))

    for combined_stack, status, radar_name, env_file_name in results:
        if status == 'ok':
            data[f"{radar_name}.png"] = combined_stack
        elif status == 'missing_env':
            skipped_missing_env += 1
            if verbose:
                print(f"Skipping {radar_name}: missing env file {env_file_name}")
        elif status == 'incomplete_env':
            skipped_incomplete_env += 1
            if verbose:
                print(f"Skipping {radar_name}: env data incomplete")
        else:
            skipped_error += 1

    skipped_total = skipped_missing_env + skipped_incomplete_env + skipped_error
    print(
        f"Loaded {len(data)} images. Skipped {skipped_total} frames "
        f"({skipped_missing_env} missing env files, {skipped_incomplete_env} incomplete env files, {skipped_error} load errors)."
    )

    return data

def _select_env_rows(env_df, as_of):
    """One selection rule for interpolation and matching-source age recovery."""
    data_cols = ["humidity", "temperature", "wind_dir", "wind_speed"]
    loc_cols = ["longitude", "latitude"]
    if as_of is not None:
        if 'timestamp' not in env_df:
            raise ValueError('Timestamped observations required for causal weather inputs')
        observation_time = pd.to_datetime(env_df['timestamp'], utc=True, errors='coerce')
        cutoff = pd.Timestamp(as_of)
        cutoff = cutoff.tz_localize('Asia/Singapore') if cutoff.tzinfo is None else cutoff
        env_df = env_df[observation_time <= cutoff.tz_convert('UTC')]
    required_cols = loc_cols + data_cols

    missing_cols = [column for column in required_cols if column not in env_df.columns]
    if missing_cols:
        return None, None

    env_df = env_df.drop(columns=[column for column in ["timestamp", "station_name"] if column in env_df.columns])
    env_df = env_df.dropna(subset=required_cols)
    # Keep both cached and uncached paths free of non-finite observations.
    env_df = env_df[np.isfinite(env_df[required_cols].to_numpy(dtype=float)).all(axis=1)]

    if env_df.empty:
        return None, None
    return env_df, observation_time.loc[env_df.index] if as_of is not None else None


def build_env_data(env_path, verbose=True, height=120, width=217, as_of=None,
                   source_bytes=None, provenance=None):
    if provenance is not None:
        provenance.clear()
    data = pd.read_csv(env_path if source_bytes is None else io.BytesIO(source_bytes))
    env_df, times = _select_env_rows(data, as_of)
    if env_df is None:
        if verbose:
            print(f"Skipping {env_path}: no complete finite causal weather rows")
        return None

    if as_of is not None:
        from runtime_timing import weather_selected, observation_bounds
        weather_selected(env_path, times)
        if provenance is not None:
            provenance['weather_observation_bounds'] = observation_bounds(times)

    loc_cols = ["longitude", "latitude"]
    station_coords = []
    station_values = {
        "temperature": [],
        "humidity": [],
        "wind_u": [],
        "wind_v": [],
    }

    for _, row in env_df.iterrows():
        pixelx, pixely = lat_long_to_pixel(
            long=row[loc_cols[0]],
            lat=row[loc_cols[1]],
            width=width,
            height=height,
        )
        station_coords.append((pixelx, pixely))

        temperature = float(row["temperature"])
        humidity = float(row["humidity"])
        wind_speed = float(row["wind_speed"])
        wind_dir = float(row["wind_dir"])
        wind_dir_rad = np.deg2rad(wind_dir)

        # Convert wind direction to U/V components using the meteorological convention.
        wind_u = -wind_speed * np.sin(wind_dir_rad)
        wind_v = -wind_speed * np.cos(wind_dir_rad)

        station_values["temperature"].append(temperature)
        station_values["humidity"].append(humidity)
        station_values["wind_u"].append(wind_u)
        station_values["wind_v"].append(wind_v)

    if not station_coords:
        return None

    station_coords = np.asarray(station_coords, dtype=np.float32)
    station_x = station_coords[:, 0]
    station_y = station_coords[:, 1]

    temperature_grid = np.zeros((height, width), dtype=np.float32)
    humidity_grid = np.zeros((height, width), dtype=np.float32)
    wind_u_grid = np.zeros((height, width), dtype=np.float32)
    wind_v_grid = np.zeros((height, width), dtype=np.float32)
    station_mask = np.zeros((height, width), dtype=np.float32)
    distance_grid = np.full((height, width), np.inf, dtype=np.float32)

    for idx, (x, y) in enumerate(station_coords):
        temperature_grid[int(y), int(x)] = station_values["temperature"][idx]
        humidity_grid[int(y), int(x)] = station_values["humidity"][idx]
        wind_u_grid[int(y), int(x)] = station_values["wind_u"][idx]
        wind_v_grid[int(y), int(x)] = station_values["wind_v"][idx]
        station_mask[int(y), int(x)] = 1.0
        distance_grid[int(y), int(x)] = 0.0

    for y in range(height):
        for x in range(width):
            if station_mask[y, x] > 0.0:
                continue

            distances = np.sqrt((station_x - x) ** 2 + (station_y - y) ** 2)
            if np.all(np.isinf(distances)):
                continue

            nearest_distance = float(np.min(distances))
            distance_grid[y, x] = nearest_distance

            weights = 1.0 / (distances**2 + 1e-8)
            weights = weights / weights.sum()

            temperature_grid[y, x] = float(np.sum(np.asarray(station_values["temperature"], dtype=np.float32) * weights))
            humidity_grid[y, x] = float(np.sum(np.asarray(station_values["humidity"], dtype=np.float32) * weights))
            wind_u_grid[y, x] = float(np.sum(np.asarray(station_values["wind_u"], dtype=np.float32) * weights))
            wind_v_grid[y, x] = float(np.sum(np.asarray(station_values["wind_v"], dtype=np.float32) * weights))

    env_stack = np.stack(
        [
            temperature_grid,
            humidity_grid,
            wind_u_grid,
            wind_v_grid,
            station_mask,
            distance_grid,
        ],
        axis=0,
    )
    return env_stack.astype(np.float32)

# testing multimodal loading 
if __name__ == "__main__":
    workspace_root = Path(__file__).resolve().parents[2]
    radar_folder = workspace_root / "data" / "70km" / "png"
    env_folder = workspace_root / "data" / "environment"

    holdout_data = load_data_multimodal(str(radar_folder), str(env_folder), verbose=False)
    print(f"Main loaded {len(holdout_data)} multimodal holdout frames")
    if holdout_data:
        first_key = next(iter(holdout_data))
        expected_shape = holdout_data[first_key].shape
        print(f"Expected shape: {expected_shape}")

        mismatched_keys = []
        for key, value in holdout_data.items():
            if value.shape != expected_shape:
                mismatched_keys.append((key, value.shape))

        if mismatched_keys:
            print("Shape mismatches found:")
            for key, shape in mismatched_keys:
                print(f"  {key}: {shape}")
        else:
            print("All holdout frames have the same shape.")
    else:
        print("No holdout frames were loaded.")
