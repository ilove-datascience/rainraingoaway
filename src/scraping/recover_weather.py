"""Repair absent weather CSVs only. Keep backfill receipts out of live telemetry."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import time
import uuid

import pandas as pd

from scraping import gov_api as api


def repair(tick, folder, *, fetch=api.fetch_once):
    if tick.tzinfo is None or tick.minute % 5 or tick.second or tick.microsecond:
        raise ValueError('An aware five-minute tick is required')
    tick = tick.astimezone(api.SINGAPORE_TZ)
    key = tick.strftime('%Y%m%d%H%M')
    path = folder / f'weather_{key}.csv'
    if path.exists():
        return 'existing'
    for offset in (0, 1, 2):
        frame = fetch(tick - timedelta(minutes=offset))
        if frame.empty or not api.usable_weather(frame, tick):
            continue
        stamps = pd.to_datetime(frame['timestamp'], utc=True)
        if stamps.isna().any() or stamps.min() < tick - timedelta(minutes=10) or stamps.max() > tick:
            continue
        raw = frame.to_csv(index=False).encode('utf8')
        receipt = dict(tick=key, recovered_at=datetime.now(timezone.utc).isoformat(),
                       query_offset_minutes=offset, sha256=hashlib.sha256(raw).hexdigest(),
                       purpose='historical_only')
        receipts = folder / 'recovery'
        receipts.mkdir(exist_ok=True)
        temp = receipts / f'{key}-{uuid.uuid4().hex}.tmp'
        try:
            temp.write_bytes(raw)
            temp.with_suffix('.json').write_text(json.dumps(receipt), encoding='utf8')
            # Atomic create only. Never replace an original or a concurrent writer.
            try:
                os.link(temp, path)
            except FileExistsError:
                return 'existing'
        finally:
            temp.unlink(missing_ok=True)
        return 'recovered'
    return 'unavailable'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ticks', nargs='+')
    args = parser.parse_args()
    for key in args.ticks:
        tick = datetime.strptime(key, '%Y%m%d%H%M').replace(tzinfo=api.SINGAPORE_TZ)
        age = datetime.now(api.SINGAPORE_TZ) - tick
        if age <= timedelta(hours=1):
            # Only allow a recent repair after the collector exhausted all retries.
            log = api.PROJECT_ROOT / 'logs' / 'rainraingoaway.log'
            marker = f'No complete causal weather rows for {key} after 4 attempts'
            if age < timedelta(minutes=25) or marker not in log.read_text(errors='ignore'):
                raise ValueError('Leave the active retry window to the collector')
        if not (api.PROJECT_ROOT / 'data' / '70km' / 'png' / f'{key}.png').is_file():
            raise ValueError('Missing corresponding radar')
        try:
            result = repair(tick, api.OUTPUT_DIR)
        except Exception as exc:
            result = type(exc).__name__
        print(key, result, flush=True)
        if result != 'existing':
            time.sleep(1)


if __name__ == '__main__':
    main()
