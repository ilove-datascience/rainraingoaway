"""Read-only operational verification summary. Run python -m verification_report."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import json
import sqlite3

from bot_verification import DATA, cell, digest, now, stamp
from telegram_code.feedback import LEGACY_WINDOW, REPORT_WINDOW, TOKEN_PREFIX
from verification_diagnostics import report as diagnostic_report


def classify(wet, observed):
    if observed is None:
        return 'unknown'
    if wet:
        return 'hit' if observed else 'false_alarm'
    return 'miss' if observed else 'correct_dry'


def movement(previous, current, later):
    if current is None:
        return 'unknown'
    if current:
        return 'onset' if previous is False else ('continuing' if previous else 'wet_unknown_start')
    if later:
        return 'wet_next_tick'
    if previous:
        return 'cleared'
    return 'dry_three_ticks' if previous is False and later is False else 'dry_incomplete'


def summary(db, feedback, at):
    db.row_factory = sqlite3.Row
    dimensions = {tuple(map(int, row[0].split(',')[:2]))
                  for row in db.execute('SELECT DISTINCT site FROM points')}
    accepted = dict(db.execute('SELECT token_hash,accepted FROM offers'))
    reports = defaultdict(set)
    seen, answered = set(), set()
    sent_forecasts = defaultdict(set)
    direct = defaultdict(set)
    forecast_keys = set()
    window = Counter()
    current_reports = Counter()
    if feedback is not None:
        if feedback.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feedback_events'").fetchone():
            for token, raining, reported in feedback.execute(
                    'SELECT token,raining,reported_at FROM feedback_events'):
                if stamp(reported) <= stamp(at):
                    current_reports['raining' if raining else 'dry'] += 1
                    if digest(token) in accepted:
                        answered.add(digest(token))
        for token, lat, lon, target, raining, kind in feedback.execute("""
            SELECT s.token,latitude,longitude,target_at,raining,kind FROM feedback_snapshots s
            LEFT JOIN feedback_reports r ON r.token=s.token"""):
            key = digest(token)
            t = datetime.fromisoformat(stamp(target))
            current = token.startswith(TOKEN_PREFIX) and len(token) == len(TOKEN_PREFIX) + 16
            if key in accepted and key not in seen:
                seen.add(key)
                sent = datetime.fromisoformat(accepted[key])
                usable = (REPORT_WINDOW.total_seconds() if current else
                          (t + LEGACY_WINDOW - max(sent,t)).total_seconds())
                window['expired' if usable <= 0 else 'under_one_minute' if usable < 60 else 'one_minute_or_more'] += 1
            if key in accepted and raining is not None:
                answered.add(key)
            if key in accepted and kind == 'forecast':
                forecast_keys.add(key)
                for w,h in dimensions:
                    sent_forecasts[cell(lat,lon,w,h), stamp(t)].add(key)
                if current:
                    continue  # Current conditions never label the forecast target.
                if raining is not None:
                    direct[key].add(raining)
                else:
                    direct.setdefault(key, set())
            if raining is not None:
                for w,h in dimensions:
                    reports[cell(lat,lon,w,h), stamp(t)].add(raining)
    window['answered'] = len(answered)
    window['unmatched_offers'] = len(accepted) - len(seen)
    batches, items, buttons = db.execute(
        'SELECT count(*),coalesce(sum(items),0),coalesce(sum(buttons),0) FROM deliveries').fetchone()
    attempts = dict(db.execute('SELECT outcome,count(*) FROM attempts GROUP BY outcome'))
    counts = Counter()
    radar, gauge, human = Counter(), Counter(), Counter()
    radar_timing, gauge_timing = Counter(), Counter()
    alert_outcomes = {'radar': Counter(), 'mm': Counter()}
    linked = set()
    for r in db.execute('SELECT * FROM verification'):
        wet = r['wet']
        counts['predicted_wet' if wet else 'predicted_dry'] += 1
        if r['generated'] >= r['target']:
            counts['late_generation'] += 1
            continue
        if r['target'] > stamp(at):
            counts['pending'] += 1
            continue
        if r['target_radar'] is not None and r['target_radar'] > .01 and r['target_center'] <= .01:
            counts['radar_wet_only_off_center'] += 1
        alerts = sent_forecasts.get((r['site'], r['target']), set()) - linked if wet else set()
        linked.update(alerts)
        for field, cutoff, outcomes, timing in [('radar',.01,radar,radar_timing),('mm',0,gauge,gauge_timing)]:
            values = [r[p+'_'+field] for p in ('previous','target','later')]
            if field == 'mm' and r['km'] is not None and r['km'] > 5:
                counts['gauge_beyond_5km'] += 1
                values = [None]*3
            states = [None if v is None else v > cutoff for v in values]
            label = classify(wet, states[1])
            outcomes[label] += 1
            if alerts:
                alert_outcomes[field][label] += len(alerts)
            if wet:
                timing[movement(*states)] += 1
        votes = reports.get((r['site'], r['target']), set())
        human['conflict' if len(votes)>1 else classify(wet,next(iter(votes),None))] += 1
    direct_votes = Counter('conflict' if len(v)>1 else classify(True,next(iter(v),None))
                           for v in direct.values())
    return dict(as_of_sgt=stamp(at), diagnostics=diagnostic_report(db),
                forecasts=counts, radar=radar, gauge_within_5km=gauge,
                current_reports=current_reports,
                forecast_offers=len(forecast_keys), linked_forecast_offers=len(linked),
                forecast_offer_observations=alert_outcomes, forecast_offer_votes=direct_votes,
                reported_same_cell=human, wet_predictions_radar_timing=radar_timing,
                wet_predictions_gauge_timing=gauge_timing, feedback_store_available=feedback is not None,
                sent_messages=batches, sent_items=items, offered_locations=buttons,
                offer_window=window, attempts=attempts)


def main():
    def reader(path):
        return sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)
    archive = DATA / 'forecast_feedback.sqlite3'
    with closing(reader(DATA / 'verification.sqlite3')) as db:
        if archive.is_file():
            with closing(reader(archive)) as feedback:
                result = summary(db, feedback, now())
        else:
            result = summary(db, None, now())
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
