"""Prospective reference-budget replication after fixing the historical replay accounting."""
from continuity import *
from qualification_stats import collect,report
import pandas as pd
TEST={'candidate':('bound','ehp','full'),'early':('bound','e','full'),'future':('bound','eh','full'),
    'scan':('bound','-','full'),'skip_only':('bound','ep','full'),'wide':('bound','ehb','full'),
    'risk':('risk','ehp','full'),'load':('load','ehp','full'),'minimum':('bound','ehp','need')}
def held():
    todo=[];counts=[20,1,15]
    for k,(site,days)in enumerate(pool().items()):
        assert len(days[30:])>=counts[k]
        for i,day in enumerate(days[30:30+counts[k]]):
            todo.append(dict(phase='mechanism',site=site,seed=6750000+100*k+i,day=day,domain='trace',profile='8B',work_frac=.12))
    for shift in [False,True]:
        for i in range(24):
            seed=6751000+int(shift)*100+i
            todo.append(dict(phase='mechanism',day=str(seed),seed=seed,site='synthetic',slots=16,group_size=4,
                  shift=shift,domain='shift'if shift else'regular',profile='8B',work_frac=.12))
    seen={(j['site'],j['day'])for j in cases()+dev()+jobs()}
    assert len(todo)==84 and not any((j['site'],j['day'])in seen for j in todo)
    return todo
def inputs_new(j):return locked_input(json.dumps(j,sort_keys=True))
def run_cell(j,pack,a,measured=True,cut=None,perturb=False):
    loc,flags,depth=TEST[a]
    class Model(Continuity):
        mode=flags
        early='e'in flags
        location=loc
        target_mode=depth
        mem_pct=20
        compute_pct=12
        speed=100
        append_fee=append_cost()
        horizon='h'in flags
        gated=not horizon
        threshold=1. if 'p'in flags else 3.6 if 'b'in flags else 0.
    x=runone(j,pack,'base.full',Model,cut,perturb)
    if cut is None:
        x.update(arm=a,location=loc,depth=depth)
        for k in ('cohost','active_ticks','blocks_chosen','thin_chosen','mem_reject','work_reject','older_sb','older_rec','older_delta','no_slots'):
            x[k]=x['counts'].get(k,0)
        assert not x['empty_starts']and not x['detached']and not x['reattached']
    return x
protect_run.prepare=inputs_new
protect_run.simulate=run_cell
TAG='continuity_confirm'
MAIN=['early','future','scan']
ABL=['skip_only','wide','risk','load','minimum']
LOCK="""Reference budget replication. Single advance decision: candidate bounded primary with early full requests, preserve history for future turns and skip a planned backup when its missing serial generation service alone exceeds one SLO, while still charging and executing any real recovery. No sparse positions, no zero-prefix reservations. 20 percent, 12 percent, 100 Mbps, common serial charging and original prompt boundaries. Separate new site-date units 20 JPL, 1 Caltech, 15 Palo Alto plus 24+24 fresh four-member staggered seeds. Task bank reused from mechanism, not unseen tasks. Primary contrasts: candidate against early (no skip/no future), future (no skip), scan (1s same initial placement) on D and A per 10,000 in both panels. 30k paired date and stratified seed bootstrap. One simultaneous 95 percent family of 12 contrasts. Separate family for ablations incl wider threshold, no future intent, risk/load and shortest feasible prefix. Report all resource changes, per-exit conditional shares and adverse movements. Secondary confirmation of a new service rule cannot change the original interaction test. No cloud activity."""
def stats():
    dat=collect(TAG,TEST,held())
    assert (dat.detached==0).all() and (dat.empty_starts==0).all()
    for k in ('digest','timing_digest','exits','N'):assert dat.groupby('seed')[k].nunique().max()==1
    report(TAG,dat,MAIN,ABL)
    q=dat.groupby(['panel','arm'],as_index=False).agg({k:'sum'for k in ['N','D','A','D_not_pre_late','loss','within','onsite','exposed_exits','total_work_h','R','network_gb','cohost','first_compute','first_wait','skip_history','deferred_intent','historical_sb','historical_rec','calls','blocks_chosen','thin_chosen','stream_cap_drop','stream_packets']})
    q['per_exit']=100*q.onsite/q.exposed_exits
    q['within_pct']=100*q.within/q.loss
    q['total_gpu_h']=q.total_work_h+q.R
    q['gb_per_session']=q.network_gb/q.N
    q.to_csv(OUT/(TAG+'-resources.csv'),index=False,encoding='utf-8-sig')
if __name__=='__main__':
    if 'stats'in sys.argv:stats()
    else:
        study(TAG,held(),list(TEST),LOCK,FF+['runs/mechanism/plan.json','runs/continuity_checked/plan.json',
              'qualification_stats.py','continuity_confirm.py','runs/qualification/plan.json','../../v8_4/local/plan.json'])
        stats()
