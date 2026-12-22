"""Locked calendar- and issue-shift evaluation, same 8B high-pressure service model."""
from fair import *
from functools import lru_cache
import gzip,datetime as dt,collections,base64,zlib,os
from pathlib import Path
from contextlib import contextmanager
ARMS=['retire','keep','repair','cost','limited']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def files():
    d={'validation.py':H/'validation.py','fair.py':H/'fair.py','controller.py':H/'analysis/controller.py','calendar-audit.json':H/'calendar-audit.json','issues.json':H/'issues.json','tasks.json':H/'tasks.json'}
    for f in ('matched_pressure.py','lab.py'):d[f]=L/f
    for f in ('solve.py','liveflow.py','ds_retire_gate.py'):d[f]=L.parent/f
    for f in ['trial.py','locked.py','confirmation-lock.json','capacity/ds_binding.py','capacity/transfer.py','coverage_lab/ds_probe36.py','coverage_lab/lease.py','coverage_lab/ds_cover_controller.py']:d[f]=H.parent/f
    for f in ['factor.py','chain_recovery/common.py','chain_recovery/maintain.py','placement_recovery/decision.py','placement_recovery/duration.py','runs/hazard/trace.pkl','workload.py','forecast_train.py','policy_run.py','journal.py','service.py','admission.py','notification_replay.py','profile_cost.py']:d[f]=H.parents[1]/'study'/f
    d['engine.py']=H.parents[2]/'v5/source_v4/engine.py'
    return {k:digest(v) for k,v in d.items()}
@lru_cache(1)
def bank3():
    data=json.loads((H/'tasks.json').read_bytes())
    previous=[r for file in ['agent','new','smith']for r in t.wl.d.load(t.wl.d.DATA/(file+'.json'))]
    for f in (H.parent/'tasks.json',H.parent/'capacity/tasks.json'):previous+=json.loads(f.read_bytes())
    assert len(data)==len({k for k,v in data})==1024 and len({str(v)for k,v in data})==1024
    assert not({k for k,v in data}&{k for k,v in previous})
    assert not({str(v)for k,v in data}&{str(v)for k,v in previous})
    return t.wl.d.load(t.wl.d.DATA/'agent.json')+data,[k for k,v in data]
def getwork(j):
    bank,keys=bank3();orig=t.wl.d.load
    def load(p):
        return bank if Path(p)==t.wl.d.DATA/'agent.json' else orig(p)
    with t.patch.dict(t.wl.base.cfg0['sections'],transfer=dict(task_keys=keys)), t.patch.object(t.wl.d,'load',load):
        b=list(t.d.clean_inputs(j))
    unit,p=t.ft.rows(j,[(g,t0,None,a,u)for g,t0,_,a,u in b[3]])
    assert unit==60 and p and b[-1]==t.wl.fingerprint([b[3],b[7]])
    return b,p
def make_plan():
    bank3()
    dates=json.loads((H/'calendar-audit.json').read_bytes())['available']
    used={(j['site'],j['day'])for j in roster('legacy')}
    assert len(dates)==134 and all((s,d)not in used and n>=8 for s,d,n in dates)
    orig=[dict(j,seed=791070000+i,phase='transfer')for i,j in enumerate(roster('legacy'))]
    fresh=[dict(orig[0],site=s,day=d,seed=791080000+i) for i,(s,d,n) in enumerate(dates)]
    assert len(orig)==216 and len({q['seed']for q in orig+fresh})==350 and not {q['day']for q in orig}&{q['day']for q in fresh}
    return dict(arms=ARMS,panels=dict(issues=orig,calendar=fresh),hashes=files(),bank_seed=270118031,method='All eligible unused dates in audited manifests including weekends. New 1024 issues in both panels. Keep and Retire identical load-first chooser, ordinary FIFO admission, same original 8B timing and receiver-bound streaming. Repair uses intermediate extensions, Cost uses duration.release, Limited applies a fixed 80% mask to Retire. Never adjust selection or code after scoring. Primary Retire-Keep, T percentage points, D and A per 10k sessions. Pair date clusters within panel, max standardized absolute deviations across six, 30000 multinomial draws using seed 271027, repeat with 7-day clusters anchored at 2019-07-01. Include each site and days with zero exits. Describe total GPU, traffic, queue, number of simultaneous losses, and all comparator outcomes. Record if empty, unable to drain or unavailable data. Same task source, not an independent production sample.')
def make(j,arm,decisions=None):
    if arm in ['retire','limited']:return gate(create(base(j,'transfer','spread'),'zero',decisions=decisions),j['seed'],80 if arm=='limited' else 100)
    if arm=='keep':return model('transfer',j,'keep')
    if arm=='cost':return create(base(j,'transfer','duration'),'zero')
    if arm=='repair':return flow(wrap(build(t.channels(frozen.model(j,'spread.step','m20'),'bound'),False,False),'keep'))
    raise ValueError(arm)
def result(j,b,p,arm,ref=None,decisions=None):
    x,z=execute(j,100,'m20','final_'+arm,b,p,lambda *_:make(j,arm,decisions),ref)
    x['row']['method']=arm
    row=mm.row_for(arm,x)
    row.update(timing=x['row']['timing_digest'],digest=x['row']['digest'],releases=z['changes'].get('released',0),gpu_stream=z['stream_work_h'],multi=sum(int(a>=2)for a,n in x['events']),multi_timely=sum(n for a,n in x['events'] if a>=2),multi_lost=sum(a for a,n in x['events']if a>=2))
    assert row['N']>0 and row['A']<=row['N'] and not z['reuse']['stats'].get('holds',0)
    if arm=='retire':
        y=z['reuse']
        obs=[q[:-1]for q in y['trace']]
        req=[(v[10],v[7],v[11]) for v in y['orders']]
        row.update(actions=digest_bytes(bytes(q[-1]for q in y['trace'])),paid=sum(v[6]for v in y['orders']),local=len(req))
        assert all(v[0]==0 for v in obs)
    else:
        obs=[];req=[]
        row.update(actions='',paid=0,local=0)
    return [row,x['events']],z,(obs,req)
def digest_bytes(b):return hashlib.sha256(b).hexdigest()
def job(pair):
    panel,j=pair
    seed=j['seed']
    dest=H/'validation'/f'{seed}.gz'
    if dest.exists():return
    b,p=getwork(j);ref=None;rows=[]
    for arm in ARMS:
        a,z,raw=result(j,b,p,arm,ref)
        if arm=='retire':ref=z;observations=raw
        rows.append(a)
    emit(dest,dict(panel=panel,seed=seed,rows=rows,measurements=observations,plan=digest(H/'freeze.json')))
def readplan():
    plan=json.loads((H/'freeze.json').read_bytes())
    assert plan==make_plan()
    return [(k,j)for k,v in plan['panels'].items()for j in v]
if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    if sys.argv[1]=='freeze':
        stable(H/'freeze.json',make_plan())
        print(dt.datetime.now(dt.timezone.utc),digest(H/'freeze.json'),len(readplan()),flush=True)
    if sys.argv[1]=='run':
        jobs=readplan()
        (H/'validation').mkdir(exist_ok=True)
        pool(job,jobs,int(sys.argv[2]))

