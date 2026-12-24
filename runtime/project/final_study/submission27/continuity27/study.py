from pathlib import Path
import sys,os,time,hashlib,gzip,json,datetime
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
P=Path(__file__).resolve().parent;A=P.parent/'allocation'
sys.path.insert(0,str(A))
import strict2 as base
from strict2 import v,inputs,CAP
sys.path.insert(0,str(P))
from elastic import elastic
from audit import trace
MODES=json.loads((P/'protocol.json').read_bytes())['modes']
def create(j,ph,arm):
    from policy import controller
    return controller(lambda scheme: prototype(j,ph,scheme),MODES[arm])
def prototype(j,ph,arm):
    size,rule=arm.split('.')
    scheme='keep' if rule=='off' else rule
    place='rank' if size=='rank' else 'spread'
    build=v.build
    with v.t.patch.object(v,'build',lambda c,h,b:build(c,h,b or size in ('pool','nolend','fifo'))):
        cls=base.create(j,ph,place+'.'+scheme)
    if rule=='off':
        class Off(cls):
            def price(self,s,end):return float('inf')
        cls=Off
    if size in ('locked','rank'):return cls
    assert size in ('pool','nolend','fifo','noearly')
    from rescue import verified
    return verified(elastic(cls,guard=size!='fifo'),loan=size!='nolend')
def aggregate(j,z,method,grid,phase):
    r=v.t.flatten(j,method,grid,z,phase)
    r.update(gen=len(z['interruptions']),wait_p99=z['wait_p99'])
    counts=[len(e['loss'])for e in z['exits_detail']]
    assert all(0<=k<=4 for k in counts) and sum(counts)==r['loss']
    assert sum(k>0 for k in counts)==r['exposed_exits']
    assert all(len(z['sets'][k])==r[k] for k in ['A','D','E'])
    assert r['A']==sum(z['first_'+k]for k in ['solo','wait','compute','already','exposed','drain'])
    return r
v.t.tidy=aggregate
def simulate(ph,j,arm,b,p,prior=None):
    x,z=v.execute(j,100,'m20','study_'+arm,b,p,lambda *_:trace(create(j,ph,arm)),prior)
    x['row']['method']=arm
    r=v.mm.row_for(arm,x)
    r.update(z['quota'],phase=ph,grid='m20',digest=z['digest'],timing=z['timing_digest'],H=z['H'],pack=z['stream_work_h'],
        released=z['changes'].get('released',0),departures=len(x['events']),**z.get('pool_detail',{}))
    assert r['peak']<=26000 and r['mean_mem']<=20.000001
    assert r['gpu_us']<=CAP[0]*r['N'] and r['wire_bytes']<=CAP[1]*r['N'] and abs(r['gpu']-r['R']-r['H']-r['pack'])<1e-6
    assert r['gpu_us']+1>=(r['H']+r['pack'])*3.6e9, (arm,j,r['gpu_us'],(r['H']+r['pack'])*3.6e9)
    r.update(z['audit_extra'],**z.get('flow',{}))
    r.update(attachments=z['attachment_us'],all_D=x['policy']['all_D'],all_A=x['policy']['all_A'])
    r.update({k:z[k] for k in ['decision_p99','G','calls','switch_time_ms','tick_time_ms','first_wait','first_compute','first_solo','first_drain','first_already','first_exposed'] if k in z})
    out=[]
    for e in z['interruptions']:
        out.append([e[k] for k in ['slack','hold','p','committed','n','acked','usable','within']])
    assert len(out)==r['gen']
    return dict(row=r,events=x['events'],interrupted=out),z
def tasks(which):
    if which=='smoke':return tasks('panel')[:30:5]
    if which=='panel':return [('prior',dict(j,seed=842100000+i))for i,(ph,j)in enumerate(v.readplan())]
    if which.startswith('batch'):
        batch=int(which[5:])
        return [('prior',dict(j,seed=842100000+i))for i,(ph,j) in enumerate(v.readplan())if i%5==batch]
    if which=='pilot':return base.roster('pilot')
    if which=='check':return base.roster('fresh')[2::5]
    if which=='other':return base.roster('fresh')[1::5]
    if which=='sub':return base.roster('fresh')[::5]
    if which=='blind':
        from rd_bank import heldout
        return heldout()
    if which=='dev':return base.roster('all')
    if which=='prev':return base.roster('fresh')
    return base.roster('pilot')[:int(which)]
def one(args):
    folder,ph,j,arms,tag=args
    dst=P/folder/f"{j['seed']}.gz"
    if dst.exists():
        assert v.getfile(dst)['tag']==tag
        return
    if ph=='fresh' and folder.startswith('blind'):
        from rd_bank import fresh
        b,p=fresh(j)
    elif ph=='prior':
        from previous import fresh
        b,p=fresh(j)
    else:b,p=inputs(ph,j)
    rows={};prior=None
    extra=None
    if any('recent' in MODES[arm].split('_') for arm in arms):
        from history import refresh
        extra=refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
    for arm in arms:
        try:item,z=simulate(ph,j,arm,b,extra if 'recent' in MODES[arm].split('_') else p,prior)
        except Exception:
            print('ERROR',arm,j,flush=True);raise
        if prior is None:prior=z
        rows[arm]=item
    v.emit(dst,dict(rows=rows,tag=tag))
def run(folder,which,arms,n):
    q=P/folder;q.mkdir(exist_ok=True)
    todo=tasks(which)
    sources=[P/'protocol.json',P/'history.py',P/'rolling.py',P/'policy.py',P/'previous.py',P/'rd_bank.py',P/'split.py',P/'audit.py',P/'rescue.py',P/'study.py',P/'elastic.py',A/'ledger.py',A/'strict2.py',A/'core.py',A/'comparator.py',A/'signals.json']
    assert (which=='blind') == folder.startswith('blind')
    if which=='blind':
        sources.extend([P/'tasks.json',P/'issues.json',P/'holdout.json'])
        assert json.loads((P/'protocol.json').read_bytes())['arms']==arms
        assert json.loads((P/'holdout.json').read_bytes())['tasks']==[list(j)for j in todo]
    plan=dict(tasks=todo,arms=arms,cap=CAP,sources={f.name:v.digest(f)for f in sources},external=v.files())
    v.stable(q/'lock.json',plan);tag=v.digest(q/'lock.json')
    cells=[(folder,ph,j,arms,tag)for ph,j in todo]
    print(len(cells),tag,arms,flush=True)
    if n==1:
        for i,a in enumerate(cells):one(a);print(i,flush=True)
    else:v.pool(one,cells,n)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3].split(','),int(sys.argv[4]))
