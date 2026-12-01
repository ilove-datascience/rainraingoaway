from copy import deepcopy
from datetime import datetime,timedelta,timezone
import json
import pytest
from timing_report import report,read_logs,FORECAST_REASON


def complete_rows():
    rows=[];base=datetime(2026,1,1,tzinfo=timezone.utc)
    def add(event,**fields):
        n=len(rows)
        rows.append(dict(schema=2,session='s',seq=n,event=event,at=(base+timedelta(seconds=n)).isoformat(),
                         monotonic_seconds=float(n),attempt_id=None,**fields))
    add('session_start');add('queue_visible',tick=202601010800)
    add('attempt_started',tick=202601010800)
    rows[-1]['attempt_id']='a'
    add('worker_started',checkpoint=dict(stable=True,sha256='f'*64));rows[-1]['attempt_id']='a'
    for tick in ('202601010750','202601010755','202601010800'):
        add('frame_selected',tick=tick,provenance_known=True,sources={k:dict(sha256='f'*64) for k in ('radar','weather')},
            weather=dict(earliest=(base-timedelta(minutes=15)).isoformat(),latest=(base-timedelta(minutes=15)).isoformat()))
        rows[-1]['attempt_id']='a'
    add('forecast_ready',total_seconds=4.);rows[-1]['attempt_id']='a'
    add('outbox_enqueued',outbox_id=1,reason=FORECAST_REASON);rows[-1]['attempt_id']='a'
    add('attempt_finished',tick=202601010800,outcome='usable');rows[-1]['attempt_id']='a'
    add('outbox_claimed',outbox_id=1)
    add('send_started',batch_id='b',outbox_ids=[1],api_called=True)
    add('notification_outcome',batch_id='b',outbox_id=1,outcome='sent',telegram_accepted=True,
        reason=FORECAST_REASON,valid_at=(base+timedelta(minutes=5)).isoformat())
    add('session_end')
    return rows


def resequence(rows):
    base=datetime(2026,1,1,tzinfo=timezone.utc)
    for n,r in enumerate(rows):r.update(seq=n,monotonic_seconds=float(n),at=(base+timedelta(seconds=n)).isoformat())
    return rows


def test_complete_accounting_and_signed_lead():
    rows=complete_rows();r=report(rows)
    assert r['evidence_complete'],r['issues']
    assert (r['opportunities_seen'],r['attempts'],r['usable_with_complete_provenance'])==(1,1,1)
    assert r['accepted_messages']==r['accepted_outbox_items']==1
    assert r['accepted_forecast_endpoint_lead_seconds']['median']==288
    rows[-2]['valid_at']=rows[0]['at']
    assert report(rows)['late_accepted_forecast_items']==1


def test_identical_duplicate_and_file_order_are_safe():
    rows=complete_rows();r=report(list(reversed(rows))+[deepcopy(rows[-2])])
    assert r['evidence_complete'] and r['identical_duplicates']==1 and r['accepted_messages']==1


@pytest.mark.parametrize('mutation', ['gap','prefix','suffix','conflict','backwards','unknown_input','unknown_checkpoint','missing_terminal','orphan_send','missing_outbox','unknown_link','wrong_frame','future_weather','unknown_event'])
def test_missing_or_invalid_evidence_never_passes(mutation):
    rows=complete_rows()
    if mutation=='gap':rows.pop(10)
    elif mutation=='prefix':rows.pop(0)
    elif mutation=='suffix':rows.pop()
    elif mutation=='conflict':rows.append(dict(rows[-2],outcome='uncertain'))
    elif mutation=='backwards':rows[5]['at']='2025-01-01T00:00:00+00:00'
    elif mutation=='unknown_input':rows[4]['provenance_known']=False
    elif mutation=='unknown_checkpoint':rows[3]['checkpoint']=None
    elif mutation=='missing_terminal':rows.pop(9)
    elif mutation=='orphan_send':rows.pop(11)
    elif mutation=='missing_outbox':rows.pop(8)
    elif mutation=='unknown_link':rows[8]['attempt_id']='not-a'
    elif mutation=='wrong_frame':rows[4]['tick']='202601010700'
    elif mutation=='future_weather':rows[4]['weather']['latest']='2027-01-01T00:00:00+00:00'
    elif mutation=='unknown_event':rows[4]['event']='nonsense'
    assert not report(rows)['evidence_complete']


@pytest.mark.parametrize('outcome',['uncertain','failed','pending'])
def test_nonacceptance_and_pending_requires_resolution(outcome):
    rows=complete_rows();rows[-2].update(outcome=outcome,telegram_accepted=False)
    r=report(rows)
    assert r['accepted_messages']==0 and r['accepted_forecast_endpoint_lead_seconds']['n']==0
    assert r['evidence_complete']==(outcome!='pending')
    assert r['uncertain_send_attempts']==(outcome=='uncertain')


def test_two_outbox_items_one_message_and_observed_notice_excluded():
    rows=complete_rows();extra=dict(rows[8],outbox_id=2,attempt_id=None)
    rows.insert(9,extra)
    start=next(r for r in rows if r['event']=='send_started');start['outbox_ids']=[1,2]
    rows.insert(-1,dict(rows[-2],outbox_id=2,reason='Radar confirms rain at your location'))
    r=report(resequence(rows))
    assert r['evidence_complete'],r['issues']
    assert r['accepted_messages']==1 and r['accepted_outbox_items']==2
    assert r['accepted_forecast_endpoint_lead_seconds']['n']==1


@pytest.mark.parametrize('outcome',['expired_before','superseded','expired_after','waiting_history','failed','future','interrupted'])
def test_attempt_outcomes_and_unresolved_opportunities(outcome):
    rows=complete_rows();rows=[rows[i] for i in (0,1,2,9,13)]
    rows[3]['outcome']=outcome
    r=report(resequence(rows))
    assert r['evidence_complete']==(outcome in ('expired_before','superseded','expired_after'))
    assert r['attempt_outcomes'][outcome]==1


def test_claim_cancellation_closes_outbox_without_send():
    rows=complete_rows()[:10]
    rows.append(dict(rows[-1],event='claim_cancelled',outbox_id=1,attempt_id=None))
    rows.append(dict(rows[-1],event='session_end'))
    r=report(resequence(rows))
    assert r['evidence_complete'] and r['send_attempts']==0


def test_restart_never_joins_ids_between_sessions():
    first=complete_rows()[:3]
    second=complete_rows()
    for row in second:row['session']='second'
    r=report(first+second)
    assert not r['evidence_complete'] and r['attempts']==2 and r['sessions']==2


def test_malformed_log_line_is_retained_as_failure(tmp_path):
    path=tmp_path/'log'
    path.write_text('\n'.join('INFO RAIN_TIMING '+json.dumps(r) for r in complete_rows())+'\nRAIN_TIMING broken')
    r=read_logs([path])
    assert not r['evidence_complete'] and r['issues']['Malformed timing lines']==1


def test_repeated_acceptance_is_not_a_second_distinct_outbox_item():
    rows=complete_rows();start=dict(rows[-3],batch_id='another');end=dict(rows[-2],batch_id='another')
    rows[-1:-1]=[start,end]
    r=report(resequence(rows))
    assert not r['evidence_complete'] and r['accepted_messages']==2 and r['accepted_outbox_items']==1


def test_empty_session_is_not_usable_evidence():
    rows=complete_rows();r=report(resequence([rows[0],rows[-1]]))
    assert not r['evidence_complete']


@pytest.mark.parametrize('index,field,value',[(11,'outbox_ids',[1,'bad']),(12,'outbox_id',None),
    (9,'outcome',[]),(4,'sources',[]),(4,'weather',['bad']),(3,'attempt_id',{}),
    (4,'event',[]),(12,'telegram_accepted',1),(5,'monotonic_seconds',float('nan'))])
def test_bad_structured_fields_are_reported_without_crashing(index,field,value):
    rows=complete_rows();rows[index][field]=value
    assert not report(rows)['evidence_complete']
