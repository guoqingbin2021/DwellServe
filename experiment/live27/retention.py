"""Recover the state of the previous receiver on the frozen path, without assuming an alternative history."""
import sys,json,gzip
from pathlib import Path
import pandas as pd,numpy as np
from plan import R,sha
from counterclock import ARCH,billed,concurrent
def attach(snap,base,losses):
    row=snap._asdict()
    last=base['last'];card=base['where'];target=base['lastpaid'];need=base['need']
    assert (snap.context_max_target,snap.ack)==(base['maxpaid'],base['ack'])
    assert bool(snap.current)==(base['active'] is not None)
    assert need==snap.context+3512 or 0<need<=12512
    rec={'paid_us':base['spent'],'claim':need,'pool_room':base['budget']-base['occupied'],
          'sample_time':base['moment'],'reason':'none','last_ack':0,'have_prior':0,'old_live':0,'prev_match':0,
          'space':0,'storage':0,'at_risk_fit':0,'timing':0,'solo_fit':0,'pin_fit':0,'previous_only':0,'taken_over':0}
    if snap.at_loss!='paid_absent':
        row.update(rec);return row
    assert target
    if not last or last['at_spent']!=base['spent'] or target['when']>last['when'] or last['card']['card']!=target['to']:
        history=[t for e in losses for t in e['loss'] if t['id']==snap.session and t['promoted']
                 and target['when']<=t['depart']<base['moment']]
        assert history,(snap,base)
        rec.update(reason='prior_takeover',previous_release='prior_takeover',taken_over=1,
                   prior_exit=history[-1]['depart'],receiver=target['to'],became_source=int(target['to']==snap.host))
        row.update(rec);return row
    assert last and card and target
    assert target['when']<=last['when']<=base['moment']
    assert last['card']['card']==card['card']==target['to']
    assert snap.previous_release==last['reason']
    assert base['spent']==last['at_spent']
    age=base['moment']-last['when']
    same_call=last['k']==snap.call
    reusable=last['prefix']//128*128
    # Old receiver must still be a different, usable survivor.
    live=card['present'] and not card['owner'] and card['card']!=snap.host
    # Permit the physical one-turn guest. Do not assume queues are empty in claims of causal benefit.
    physical=live and card['tenants']<3 and card['other']+need<=26000
    resident=physical and reusable>0 and card['other']+card['standby']+last['prefix']+512<=26000 and base['occupied']+last['prefix']+512<=base['budget']
    left=int(snap.context+snap.age-reusable)
    assert left>0 and reusable<=snap.context+snap.age
    light=billed(left,reusable)
    expense=concurrent(left,reusable)if card['gens'] else light
    rec.update(reason=last['reason'],last_ack=last['prefix'],have_prior=int(reusable>0),old_live=int(live),
      prev_match=int(same_call),space=int(physical),storage=int(resident),at_risk_fit=int(reusable>0 and physical),
      timing=int(reusable>0 and physical and expense<=snap.slack),solo_fit=int(reusable>0 and physical and light<=snap.slack),
      pin_fit=int(resident and expense<=snap.slack),previous_only=int(snap.call>last['k']),
      previous_turns=snap.call-last['k'],since_drop=age,receiver=card['card'],previous_host=last['origin'],
      slot_free=26000-card['other'],storage_free=26000-card['other']-card['standby'],active_streams=card['gens'],
      release_state=last['state'],old_claim=last['reservation'],previous_pos=last['ctx'],
      boundary_ack=reusable,optimistic_service=expense,solo_service=light,last_paid=target['n'],
      change_primary=int(snap.host!=last['origin']),remaining=left)
    row.update(rec);return row
def main(dest,partial=False):
    path=R/'ledger'
    events=pd.read_csv(R/'witnesses.csv')
    seen=set();records=[]
    for file in sorted(path.glob('*.gz')):
        seed,k,_=file.stem.split('-');seed=int(seed);k=int(k)
        raw=json.loads(gzip.decompress(file.read_bytes()))
        assert sha(ARCH/'evidence/panel'/file.name)==raw['source'] and sha(R/'ledger.py')==raw['code']
        assert (seed,k) not in seen;seen.add((seed,k))
        archived=json.loads(gzip.decompress((ARCH/'evidence/panel'/file.name).read_bytes()))['rows']
        for arm,short in [('keep_joint_marg','Joint'),('both_load_marg','Load')]:
            rows=events[(events.seed==seed)&(events.k==k)&(events.policy==short)]
            bykey={tuple(a['event']):a for a in raw['trace'][arm]}
            assert len(bykey)==len(rows)
            for s in rows.itertuples(index=False):records.append(attach(s,bykey[s.host,s.session,s.call],archived[arm]['detail']))
    if not partial:assert len(seen)==162 and len(records)==len(events)
    out=R/dest;out.mkdir(exist_ok=True,parents=True)
    full=pd.DataFrame(records)
    full.to_csv(out/'annotated.csv',index=False,float_format='%.10g',lineterminator='\n')
    q=full[full.status=='missing']
    r=q[q.at_loss=='paid_absent']
    stats=r.groupby(['policy','k']).agg(missing_after_payment=('policy','size'),
        taken_over=('taken_over','sum'),previous_known=('have_prior','sum'),same_turn=('prev_match','sum'),surviving=('old_live','sum'),physical=('space','sum'),
        physical_acked=('at_risk_fit','sum'),no_extra_eviction=('storage','sum'),solo_estimate=('solo_fit','sum'),
        optimistic_queued_zero=('timing','sum'),no_eviction_service=('pin_fit','sum'),
        seconds_since_release=('since_drop','median'),previous_len=('last_ack','median'),spent_us=('paid_us','sum')).reset_index()
    stats.to_csv(out/'retention.csv',index=False,float_format='%.10g',lineterminator='\n')
    print('verified',len(seen),'jobs',len(records),'events')
    print(stats.to_string(index=False))
if __name__=='__main__':main(sys.argv[1],'--partial'in sys.argv)
