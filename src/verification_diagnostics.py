"""Diagnostics from the actual live inference. Never rerun inference or change decisions."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path

SGT = timezone(timedelta(hours=8))

SCHEMA = """
CREATE TABLE IF NOT EXISTS input_attempts(tick TEXT, recorded TEXT, outcome TEXT);
CREATE TABLE IF NOT EXISTS model_inputs(
 generated TEXT PRIMARY KEY, observed TEXT, target TEXT, checkpoint TEXT,
 sha256 TEXT, stable INTEGER, frame_count INTEGER, frames TEXT, gates TEXT);
CREATE TABLE IF NOT EXISTS model_outputs(
 site TEXT, observed TEXT, generated TEXT, pixels TEXT, spatial_removed INTEGER,
 spatial_veto INTEGER, PRIMARY KEY(site,observed));
"""


def sample(prediction, x, y):
    """Native, unflipped output indices. Mirror the cross used by local_rain."""
    from telegram_code.forecast_mask import RAIN_PROBABILITY_THRESHOLD, MIN_COMPONENT_SIZE
    from telegram_code.forecast_policy import RAIN_THRESHOLD
    import numpy as np
    prob = prediction['rain_probability']
    h, w = prob.shape
    if any(prediction[k].shape != (h,w) for k in
           ('actual_radar','before_clamp','raw_prediction','cleaned_mask','gated_prediction','rain_logits')):
        raise ValueError('Verification grid mismatch')
    # Compare in the original dtype, including float32 scores at the cutoff.
    cutoff = np.asarray(RAIN_PROBABILITY_THRESHOLD, dtype=prob.dtype)
    pixels = []
    for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        i,j = y+dy,x+dx
        if 0 <= i < h and 0 <= j < w:
            pixels.append(dict(dx=dx, dy=dy, logit=float(prediction['rain_logits'][i,j]),
                               last_radar=float(prediction['model_last_radar'][i,j]),
                               delta=float(prediction['model_delta'][i,j]),
                               probability=float(prob[i,j]), intensity=float(prediction['before_clamp'][i,j]),
                               raw=float(prediction['raw_prediction'][i,j]),
                               above=bool(prob[i,j] >= cutoff), kept=bool(prediction['cleaned_mask'][i,j]),
                               final=float(prediction['gated_prediction'][i,j])))
    removed = sum(p['above'] and not p['kept'] for p in pixels)
    veto = (any(p['above'] and p['raw'] >= RAIN_THRESHOLD for p in pixels)
            and all(p['final'] < RAIN_THRESHOLD for p in pixels))
    gates = dict(probability=RAIN_PROBABILITY_THRESHOLD, min_pixels=MIN_COMPONENT_SIZE, intensity=RAIN_THRESHOLD)
    return json.dumps(pixels, allow_nan=False), removed, int(veto), gates


def quality(frame, folder, generated):
    """Check the exact weather file in the writer, never in the model worker."""
    import pandas as pd
    import numpy as np
    details = dict(frame)
    try:
        tick = datetime.strptime(str(frame['tick']), '%Y%m%d%H%M')
        details['radar_age_s'] = (datetime.fromisoformat(generated)-tick).total_seconds()
        src = frame['sources']['weather']
        name = Path(src['name']).name
        weather_tick = datetime.strptime(name, 'weather_%Y%m%d%H%M.csv')
        details['weather_fallback_s'] = (tick-weather_tick).total_seconds()
        bounds = frame.get('weather') or {}
        for edge in ('earliest','latest'):
            if bounds.get(edge):
                t = datetime.fromisoformat(bounds[edge]).astimezone(SGT).replace(tzinfo=None)
                details[edge+'_age_s'] = (datetime.fromisoformat(generated)-t).total_seconds()
        data = (folder/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != src.get('sha256'):
            return dict(details, quality='changed_source')
        df = pd.read_csv(io.BytesIO(data))
        times = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
        cutoff = pd.Timestamp(tick, tz=SGT)
        valid = times <= cutoff
        details['invalid_times'] = int(times.isna().sum())
        details['future_rows'] = int((times > cutoff).sum())
        details['eligible_rows'] = int(valid.sum())
        fields = ('temperature','humidity','wind_dir','wind_speed','latitude','longitude')
        missing = {}
        complete = valid.copy()
        for field in fields:
            finite = np.isfinite(pd.to_numeric(df[field], errors='coerce')) if field in df else pd.Series(False,index=df.index)
            missing[field] = int((valid & ~finite).sum())
            complete &= finite
        details['missing_or_invalid'] = missing
        details['complete_rows'] = int(complete.sum())
        for field in ('wind_dir','wind_speed'):
            offset = field+'_offset_seconds'
            if offset in df:
                seconds = pd.to_numeric(df.loc[complete,offset], errors='coerce')
                wind = times[complete] + pd.to_timedelta(seconds, unit='s')
                details[field+'_future'] = int((wind > cutoff).sum())
                details[field+'_unknown_offset'] = int(wind.isna().sum())
        details['quality'] = 'verified'
    except Exception as exc:
        details['quality'] = 'unknown'
        details['error'] = type(exc).__name__
    return details


def save(db, values, folder):
    site, observed, target, generated, checkpoint, frames, pixels, removed, veto, gates = values
    if not db.execute('SELECT 1 FROM points WHERE site=? AND observed=? AND generated=?',
                      (site,observed,generated)).fetchone():
        return
    if not db.execute('SELECT 1 FROM model_inputs WHERE generated=?',(generated,)).fetchone():
        info = checkpoint if isinstance(checkpoint,dict) else {}
        records = [quality(f, folder, generated) for f in frames]
        db.execute('INSERT INTO model_inputs VALUES(?,?,?,?,?,?,?,?,?)',
                   (generated,observed,target,info.get('name'),info.get('sha256'),info.get('stable'),
                    len(records), json.dumps(records), json.dumps(gates)))
    db.execute('INSERT OR IGNORE INTO model_outputs VALUES(?,?,?,?,?,?)',
               (site,observed,generated,pixels,removed,veto))


def report(db):
    counts = Counter()
    ages = []
    for observed, sha, frames in db.execute('SELECT observed,sha256,frames FROM model_inputs'):
        counts['inferences'] += 1
        counts['unknown_checkpoints'] += int(not sha)
        t = datetime.fromisoformat(observed)
        ticks = [(t-timedelta(minutes=m)).strftime('%Y%m%d%H%M') for m in (10,5,0)]
        records = json.loads(frames)
        counts['unexpected_history'] += int([str(f['tick']) for f in records] != ticks)
        for f in records:
            counts['frame_uses'] += 1
            counts['older_weather_file'] += int(f.get('weather_fallback_s',0)>0)
            counts['unverified_weather'] += int(f['quality']!='verified')
            counts['partial_weather'] += int(any(f.get('missing_or_invalid',{}).values()))
            counts['unknown_weather_age'] += int('latest_age_s' not in f)
            counts['wind_after_frame'] += int(any(f.get(k,0)>0 for k in ('wind_dir_future','wind_speed_future')))
            if 'latest_age_s' in f:
                ages.append(f['latest_age_s'])
    n,removed,veto = db.execute('SELECT count(*),sum(spatial_removed>0),sum(spatial_veto) FROM model_outputs').fetchone()
    counts.update(dict(outputs=n, any_pixel_removed=removed or 0, spatial_veto=veto or 0))
    counts['missing_outputs'] = db.execute("""SELECT count(*) FROM points p LEFT JOIN model_outputs m
        USING(site,observed,generated) WHERE p.forecast IS NOT NULL AND m.site IS NULL""").fetchone()[0]
    return dict(counts=counts, max_latest_weather_age_s=max(ages, default=None),
                attempts=dict(db.execute('SELECT outcome,count(*) FROM input_attempts GROUP BY outcome')))
