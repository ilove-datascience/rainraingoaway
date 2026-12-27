"""Read-only wind coverage audit. Emit independent and co-located pairs as JSON lines."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import sqlite3
from contextlib import closing

SGT = timezone(timedelta(hours=8))


def pairs(db, tick, generated):
    # Resolve revisions only after filtering on receipt time.
    readings = {}
    for source, station, observed, payload in db.execute("""
        SELECT source, station, observed, payload FROM observations
        WHERE source IN ('wind-direction','wind-speed') AND received <= ?
          AND observed BETWEEN ? AND ? ORDER BY received""",
        (generated.astimezone(timezone.utc).isoformat(),
         (tick - timedelta(minutes=10)).astimezone(timezone.utc).isoformat(),
         tick.astimezone(timezone.utc).isoformat())):
        readings.setdefault((station, observed), {})[source] = json.loads(payload)
    result = {}
    for (station, observed), fields in sorted(readings.items()):
        d, s = fields.get('wind-direction'), fields.get('wind-speed')
        if d and s and d['coords'] == s['coords']:
            result[station] = dict(observed=observed, coords=d['coords'],
                                   degrees=d['value'], knots=s['value'])
    return result


def match(rows, wind):
    matches = {}
    missing = []
    for r in rows:
        if r.get('wind_dir') and r.get('wind_speed'):
            continue
        station = r['station_id']
        missing.append(station)
        if r.get('wind_dir') or r.get('wind_speed') or not all(
                r.get(k) for k in ('latitude','longitude','humidity','temperature')):
            continue
        coords = [float(r['latitude']), float(r['longitude'])]
        t = datetime.fromisoformat(r['timestamp'])
        candidates = [key for key, v in wind.items() if v['coords'] == coords
                      and abs(datetime.fromisoformat(v['observed']) - t) <= timedelta(minutes=2)]
        if len(candidates) == 1:
            matches[station] = candidates[0]
    return missing, matches


def audit(data, limit=12):
    def connect(name):
        return sqlite3.connect((data / name).resolve().as_uri() + '?mode=ro', uri=True)
    with closing(connect('verification.sqlite3')) as v, closing(connect('observations.sqlite3')) as w:
        for observed, generated, frames in v.execute(
                'SELECT observed,generated,frames FROM model_inputs ORDER BY generated DESC LIMIT ?', (limit,)):
            tick = datetime.fromisoformat(observed).replace(tzinfo=SGT)
            issued = datetime.fromisoformat(generated).replace(tzinfo=SGT)
            wind = pairs(w, tick, issued)
            entry = dict(tick=observed, generated=generated, wind=wind)
            source = json.loads(frames)[-1]['sources']['weather']
            entry['weather_file'] = Path(source['name']).name
            path = data / 'environment' / entry['weather_file']
            raw = path.read_bytes() if path.is_file() else None
            if raw is None or hashlib.sha256(raw).hexdigest() != source['sha256']:
                yield dict(entry, error='weather source missing or changed')
                continue
            rows = [r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
                    if datetime.fromisoformat(r['timestamp']) <= tick]
            missing, matches = match(rows, wind)
            yield dict(entry, rows=len(rows), missing=missing, colocated=matches)


if __name__ == '__main__':
    import sys
    for result in audit(Path(sys.argv[1]) if len(sys.argv) > 1 else Path('data')):
        print(json.dumps(result))
