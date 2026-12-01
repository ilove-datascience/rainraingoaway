"""Read-only accounting of bounded RAIN_TIMING logs. No inferred successes."""
from collections import Counter, defaultdict
from datetime import datetime,timedelta,timezone
import json
import math
from statistics import median

FORECAST_REASON = 'Rain is predicted at your location'
TERMINAL_OPPORTUNITY = {'usable','expired_before','expired_after','superseded'}


def distribution(values):
    values = sorted(values)
    return dict(n=len(values),minimum=values[0],median=median(values),maximum=values[-1]) if values else dict(n=0)


def report(records):
    issues=[];unique={};duplicates=0
    for row in records:
        if not isinstance(row,dict) or row.get('schema')!=2:
            issues.append('Unsupported or missing schema');continue
        session,seq=row.get('session'),row.get('seq')
        if not isinstance(session,str) or not isinstance(seq,int) or isinstance(seq,bool) or seq<0:
            issues.append('Invalid session/sequence');continue
        key=(session,seq)
        if key in unique:
            if unique[key]==row:duplicates+=1
            else:issues.append(f'Conflicting duplicate {session}:{seq}')
        else:unique[key]=row
    sessions=defaultdict(list)
    for (session,seq),row in sorted(unique.items()):sessions[session].append(row)
    starts={};ends=defaultdict(list);workers=defaultdict(list);ready=defaultdict(list);frames=defaultdict(list)
    opportunities={};final_op=set();enqueued={};sends={};outcomes=defaultdict(list);outbox_final=set()
    queue_seconds=[];worker_seconds=[];send_seconds=[];accepted_leads=[];unlinked=0
    weather_oldest=[];weather_newest=[];outbox_wait=[]
    for session,rows in sessions.items():
        if rows[0]['seq']!=0 or rows[0].get('event')!='session_start':issues.append(f'Missing session start: {session}')
        if rows[-1].get('event')!='session_end':issues.append(f'Missing session end: {session}')
        if sum(r.get('event')=='session_start' for r in rows)!=1 or sum(r.get('event')=='session_end' for r in rows)!=1:
            issues.append('Duplicate/missing session boundary')
        previous_seq=-1;previous_wall=None;previous_mono=None
        for row in rows:
            if row['seq']!=previous_seq+1:issues.append(f'Sequence gap: {session}:{row["seq"]}')
            previous_seq=row['seq']
            try:
                wall=datetime.fromisoformat(row['at']);mono=row['monotonic_seconds']
                if wall.tzinfo is None or isinstance(mono,bool) or not isinstance(mono,(int,float)) or not math.isfinite(mono):raise ValueError()
                if previous_wall and wall<previous_wall:issues.append(f'Wall clock reversed: {session}:{row["seq"]}')
                if previous_mono is not None and mono<previous_mono:issues.append(f'Monotonic time reversed: {session}:{row["seq"]}')
                previous_wall,previous_mono=wall,mono
            except (KeyError,TypeError,ValueError):issues.append('Invalid clock');continue
            event=row.get('event');attempt=(session,row.get('attempt_id'));op=(session,row.get('tick'))
            if not isinstance(event,str):issues.append('Invalid event type');continue
            if row.get('attempt_id') is not None and not isinstance(row['attempt_id'],str):
                issues.append('Invalid attempt ID');continue
            if event in ('queue_visible','attempt_started','attempt_finished') and (type(row.get('tick')) is not int):
                issues.append('Invalid opportunity tick');continue
            if event in ('outbox_enqueued','outbox_claimed','claim_cancelled','outbox_abandoned','notification_outcome') and type(row.get('outbox_id')) is not int:
                issues.append('Invalid outbox ID');continue
            if event in ('send_started','notification_outcome') and not isinstance(row.get('batch_id'),str):
                issues.append('Invalid batch ID');continue
            if event=='send_started' and (not isinstance(row.get('outbox_ids'),list) or
                    not all(type(v) is int for v in row['outbox_ids']) or type(row.get('api_called')) is not bool):
                issues.append('Invalid send fields');continue
            if event in ('attempt_finished','notification_outcome') and not isinstance(row.get('outcome'),str):
                issues.append('Invalid outcome');continue
            if event not in {'session_start','session_end','queue_visible','attempt_started','attempt_finished',
                             'worker_started','forecast_ready','frame_selected','outbox_enqueued','send_started',
                             'notification_outcome','claim_cancelled','outbox_abandoned','outbox_claimed','notification_suppressed'}:
                issues.append('Unknown event type')
            if event=='queue_visible':opportunities.setdefault(op,row)
            elif event=='attempt_started':
                if attempt[1] is None or attempt in starts:issues.append('Duplicate/missing attempt ID')
                starts[attempt]=row
            elif event=='attempt_finished':
                ends[attempt].append(row)
                if row.get('outcome') in TERMINAL_OPPORTUNITY:final_op.add(op)
            elif event=='worker_started':workers[attempt].append(row)
            elif event=='forecast_ready':ready[attempt].append(row)
            elif event=='frame_selected':frames[attempt].append(row)
            elif event=='outbox_enqueued':
                key=(session,row.get('outbox_id'))
                if key in enqueued:issues.append('Duplicate outbox creation')
                enqueued[key]=row
            elif event=='send_started':
                batch=(session,row.get('batch_id'))
                if batch[1] is None or batch in sends:issues.append('Duplicate/missing batch ID')
                sends[batch]=row
            elif event=='notification_outcome':outcomes[(session,row.get('batch_id'))].append(row)
            elif event in ('claim_cancelled','outbox_abandoned'):
                outbox_final.add((session,row.get('outbox_id')))
                if (session,row.get('outbox_id')) not in enqueued:issues.append('Unknown backlog creation')
            elif event=='outbox_claimed' and (session,row.get('outbox_id')) not in enqueued:issues.append('Unknown backlog creation')
    source_complete=0
    for key,start in starts.items():
        op=(key[0],start.get('tick'))
        if op not in opportunities:issues.append('Attempt without queue visibility')
        elif opportunities[op]['seq']>=start['seq']:issues.append('Attempt before queue visibility')
        terminal=ends.get(key,[])
        if len(terminal)!=1:issues.append('Missing/duplicate attempt terminal');continue
        end=terminal[0]
        if end.get('tick')!=start.get('tick') or end['seq']<=start['seq']:issues.append('Invalid attempt terminal join')
        if end.get('outcome')=='interrupted':issues.append('Interrupted attempt')
        if end.get('outcome') not in TERMINAL_OPPORTUNITY|{'waiting_history','failed','future','interrupted'}:
            issues.append('Unknown attempt outcome')
        if workers.get(key) and op in opportunities:
            elapsed=workers[key][0]['monotonic_seconds']-opportunities[op]['monotonic_seconds']
            if elapsed<0:issues.append('Negative queue duration')
            else:queue_seconds.append(elapsed)
        if end.get('outcome')=='usable':
            w=workers.get(key,[]);r=ready.get(key,[]);f=frames.get(key,[])
            good=len(w)==1 and len(r)==1 and len(f)==3
            checkpoint=w[0].get('checkpoint') if w else None
            good=good and isinstance(checkpoint,dict) and checkpoint.get('stable') and bool(checkpoint.get('sha256'))
            ticks={str(frame.get('tick')) for frame in f}
            try:
                tick=datetime.strptime(str(start['tick']),'%Y%m%d%H%M')
                expected={(tick-timedelta(minutes=h)).strftime('%Y%m%d%H%M') for h in (0,5,10)}
                good=good and ticks==expected
            except (KeyError,ValueError):good=False
            good=good and all(start['seq']<v['seq']<end['seq'] for v in w+r+f)
            if w and r:good=good and all(w[0]['seq']<v['seq']<r[0]['seq'] for v in f)
            for frame in f:
                weather=frame.get('weather') or {};sources=frame.get('sources') or {}
                if not isinstance(weather,dict) or not isinstance(sources,dict):good=False;continue
                good=good and frame.get('provenance_known') and bool(weather.get('earliest')) and bool(weather.get('latest'))
                good=good and all(isinstance(sources.get(k),dict) and isinstance(sources[k].get('sha256'),str)
                                  and len(sources[k]['sha256'])==64 for k in ('radar','weather'))
                try:
                    cutoff=datetime.strptime(str(frame['tick']),'%Y%m%d%H%M').replace(tzinfo=timezone(timedelta(hours=8)))
                    lo,hi=(datetime.fromisoformat(weather[k]) for k in ('earliest','latest'))
                    good=good and lo<=hi<=cutoff
                    if lo<=hi<=cutoff:
                        weather_oldest.append((cutoff-lo).total_seconds());weather_newest.append((cutoff-hi).total_seconds())
                except (ValueError,TypeError,KeyError):good=False
            if good:source_complete+=1
            else:issues.append('Incomplete usable-forecast provenance')
            if r:
                duration=r[0].get('total_seconds')
                if isinstance(duration,(int,float)) and math.isfinite(duration) and duration>=0:worker_seconds.append(duration)
                else:issues.append('Invalid worker duration')
    for key in ends:
        if key not in starts:issues.append('Orphan attempt terminal')
    for group in (workers,ready,frames):
        for key in group:
            if key not in starts:unlinked+=len(group[key])
    if unlinked:issues.append('Unlinked worker/input records (possibly manual forecasts)')
    if set(opportunities)-final_op:issues.append('Unresolved visible opportunities')
    if final_op-set(opportunities):issues.append('Terminal opportunity without queue visibility')
    accepted_batches=0;accepted_items=0;uncertain_batches=0;accepted_ids=set()
    for key,start in sends.items():
        results=outcomes.get(key,[]);ids=start.get('outbox_ids',[])
        if not ids or len(ids)!=len(set(ids)) or sorted(r.get('outbox_id') for r in results)!=sorted(ids):
            issues.append('Incomplete/duplicate batch outcomes');continue
        states={r.get('outcome') for r in results}
        if len(states)!=1:issues.append('Conflicting batch outcomes');continue
        outcome=next(iter(states))
        if outcome not in ('sent','pending','failed','uncertain'):issues.append('Unknown send outcome')
        if any(type(r.get('telegram_accepted')) is not bool or r['telegram_accepted']!=(outcome=='sent') for r in results):issues.append('Invalid acceptance flag')
        if any(r['seq']<=start['seq'] for r in results):issues.append('Outcome before send start')
        if outcome=='sent' and not start.get('api_called'):issues.append('Accepted without API call')
        if outcome=='sent':accepted_batches+=1
        if outcome=='uncertain':uncertain_batches+=1
        for row in results:
            outbox=(key[0],row['outbox_id']);creation=enqueued.get(outbox)
            if not creation:issues.append('Unknown outbox creation/linkage')
            elif creation.get('attempt_id') and (key[0],creation['attempt_id']) not in starts:issues.append('Unknown forecast linkage')
            elif row.get('reason')==FORECAST_REASON and not creation.get('attempt_id'):issues.append('Missing forecast linkage')
            if creation and row.get('reason')==FORECAST_REASON:
                linked=(key[0],creation.get('attempt_id'))
                terminal=ends.get(linked,[])
                if not ready.get(linked) or len(terminal)!=1 or terminal[0].get('outcome')!='usable':
                    issues.append('Forecast notice without usable forecast')
            if creation and creation['seq']>=start['seq']:issues.append('Outbox creation after send')
            if creation and start.get('api_called'):
                elapsed=start['monotonic_seconds']-creation['monotonic_seconds']
                if elapsed<0:issues.append('Negative outbox wait')
                else:outbox_wait.append(elapsed)
            if outcome=='sent':
                if outbox in accepted_ids:issues.append('Outbox accepted more than once')
                else:accepted_ids.add(outbox);accepted_items+=1
            if outcome in ('sent','failed','uncertain'):outbox_final.add(outbox)
            if outcome=='sent' and row.get('reason')==FORECAST_REASON:
                try:
                    lead=(datetime.fromisoformat(row['valid_at'])-datetime.fromisoformat(row['at'])).total_seconds()
                    if not math.isfinite(lead):raise ValueError()
                    accepted_leads.append(lead)
                except (ValueError,TypeError,KeyError):issues.append('Invalid forecast lead')
        if start.get('api_called'):
            elapsed=max(r['monotonic_seconds'] for r in results)-start['monotonic_seconds']
            if elapsed<0:issues.append('Negative API duration')
            else:send_seconds.append(elapsed)
    if set(outcomes)-set(sends):issues.append('Orphan send outcomes')
    if set(enqueued)-outbox_final:issues.append('Unresolved outbox events')
    if not sessions:issues.append('No valid sessions')
    if not opportunities:issues.append('No observed forecast opportunities')
    return dict(schema=1,evidence_complete=not issues,issues=dict(Counter(issues)),
        sessions=len(sessions),records=len(unique),identical_duplicates=duplicates,
        opportunities_seen=len(opportunities),opportunities_terminal=len(final_op),
        attempts=len(starts),attempt_outcomes=dict(Counter(v[0].get('outcome') for v in ends.values() if len(v)==1)),
        usable_with_complete_provenance=source_complete,outbox_created=len(enqueued),outbox_terminal=len(outbox_final),
        send_attempts=len(sends),api_calls=sum(bool(r.get('api_called')) for r in sends.values()),
        accepted_messages=accepted_batches,accepted_outbox_items=accepted_items,uncertain_send_attempts=uncertain_batches,
        queue_to_worker_seconds=distribution(queue_seconds),worker_seconds=distribution(worker_seconds),
        selected_weather_oldest_age_seconds=distribution(weather_oldest),selected_weather_newest_age_seconds=distribution(weather_newest),
        outbox_commit_to_api_attempt_seconds=distribution(outbox_wait),
        api_attempt_seconds=distribution(send_seconds),accepted_forecast_endpoint_lead_seconds=distribution(accepted_leads),
        late_accepted_forecast_items=sum(v<=0 for v in accepted_leads),
        coverage_scope='Observed model-ready queue only; no inferred scheduled slots or upstream availability.',
        live_qualified=False,device_delivery_measured=False)


def read_logs(paths):
    records=[];errors=0;bytes_read=0
    for path in paths:
        with open(path,encoding='utf-8') as stream:
            for line in stream:
                bytes_read+=len(line.encode('utf-8'))
                if bytes_read>100*1024*1024 or len(records)>=250000:
                    return dict(evidence_complete=False,issues={'Input limit exceeded':1},live_qualified=False)
                if 'RAIN_TIMING ' not in line:continue
                try:records.append(json.loads(line.split('RAIN_TIMING ',1)[1]))
                except (ValueError,TypeError):errors+=1
    result=report(records)
    if errors:
        result['evidence_complete']=False;result['issues']['Malformed timing lines']=errors
    return result
