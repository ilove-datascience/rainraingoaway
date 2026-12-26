import hashlib
import json
import queue
import sqlite3
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pytest

import bot_verification as v
import runtime_timing as timing
import verification_diagnostics as diag
from telegram_code.forecast_mask import clean_rain_mask
from telegram_code.local_rain import local_rain
from masking import upperLat, lowerLong


def example():
    now = datetime(2026,12,26,12)
    prob = np.zeros((10,10),np.float32)
    prob[0,0] = .55
    prob[5:, :5] = .8
    mask = clean_rain_mask(prob)
    raw = np.full(prob.shape, .2, np.float32)
    raw[0,1] = -.25
    clipped = raw.clip(min=0)
    return dict(actual_radar=np.zeros_like(prob), observed_at=now, generated_at=now+timedelta(seconds=90),
                next_tick=now+timedelta(minutes=5),before_clamp=raw,raw_prediction=clipped,
                model_last_radar=clipped,model_delta=raw-clipped,rain_probability=prob,
                rain_logits=prob,cleaned_mask=mask,gated_prediction=clipped*mask,
                checkpoint=dict(name='model.pkl',stable=True,sha256='abc'))


def test_native_orientation_edge_and_threshold():
    p = example()
    pixels,n,veto,gates = diag.sample(p,0,0)
    values = json.loads(pixels)
    assert len(values)==3 and values[0]['above'] and not values[0]['kept']
    assert values[1]['intensity']==-.25 and values[1]['raw']==0
    assert (n,veto)==(1,1)
    assert diag.sample(p,0,9)[2]==0
    assert json.loads(diag.sample(p,0,9)[0])[0]['kept']
    assert local_rain(np.flipud(p['gated_prediction']),upperLat,lowerLong)[0]==max(r['final'] for r in values)


def test_quality_is_exact_and_isolated(tmp_path):
    path=tmp_path/'weather_202612261155.csv'
    path.write_text('timestamp,longitude,latitude,humidity,temperature,wind_dir,wind_speed,wind_speed_offset_seconds\n'
                    '2026-12-26T11:55:00+08:00,103.8,1.3,80,30,90,5,360\n'
                    '2026-12-26T11:55:00+08:00,103.8,1.3,,30,90,5,0\n'
                    '2026-12-26T12:05:00+08:00,103.8,1.3,81,30,90,5,0\n')
    meta=dict(sources=dict(weather=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())),
              weather_observation_bounds=dict(latest='2026-12-26T03:55:00+00:00'))
    with timing.capture_frames() as frames:
        timing.frame_selected('cache',meta,'202612261200')
    timing.frame_selected('inline',meta,'202612261205')
    assert len(frames)==1 and 'path' not in frames[0]['sources']['weather']
    def check():
        return diag.quality(frames[0],tmp_path,'2026-12-26 12:02:00')
    q=check()
    assert q['quality']=='verified' and q['weather_fallback_s']==300
    assert q['latest_age_s']==420 and q['radar_age_s']==120
    assert q['complete_rows']==q['future_rows']==q['missing_or_invalid']['humidity']==1
    assert q['wind_speed_future']==1
    path.write_text('replaced')
    assert check()['quality']=='changed_source'
    assert 'complete_rows' not in check()


def test_first_forecast_wins_and_failure_keeps_point():
    db=sqlite3.connect(':memory:')
    try:
        db.executescript(v.SCHEMA)
        db.executescript(v.SCHEMA)
        row=dict(latitude=upperLat,longitude=lowerLong,mode='automatic',alerts_enabled=True)
        p=example()
        with patch.multiple(v,_enabled=True,_events=queue.Queue()):
            timing.finish(202612261200,'usable')
            for n in range(3):
                p['generated_at']+=timedelta(seconds=1)
                if n==2:
                    p['observed_at']+=timedelta(minutes=5)
                    p['rain_logits'][0,0]=np.nan
                v.record_point(row,p,0,0,300)
                while not v._events.empty():
                    v.save(db,*v._events.get_nowait())
        assert db.execute('SELECT checkpoint,sha256,generated FROM model_inputs').fetchall()==[
            ('model.pkl','abc','2026-12-26 12:01:31')]
        result=diag.report(db)
        assert result['attempts']=={'usable':1}
        assert result['counts']['unexpected_history']==1
        assert result['counts']['spatial_veto']==result['counts']['missing_outputs']==1
    finally:
        db.close()
