"""Run CPU discrete-event replay locally from the original project. Independent of any cloud service."""
from pathlib import Path
import sys,importlib.util,hashlib,json
P=Path(__file__).resolve().parent
S=P.parent/'continuity27'
sys.path.insert(0,str(S))
spec=importlib.util.spec_from_file_location('paired_study',S/'study.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
sys.path.insert(0,str(P))
from policy import controller
from offline import oracle
from previous import fresh
from history import refresh
v=base.v
def make(j,ph,arm):
    rule='filter' if arm in ('online','placement') else 'keep'
    cls=controller(lambda z:base.prototype(j,ph,z),'recent_fit_chain_roll_burst_'+rule)
    return oracle(cls,arm)
base.create=make
def one(x):
    ph,j,q,arms,tag=x
    f=P/q/f"{j['seed']}.gz"
    if f.exists():
        assert v.getfile(f)['tag']==tag
        return
    b,p=fresh(j)
    h=refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
    rows={};prior=None
    for arm in arms:
        try:
            item,z=base.simulate(ph,j,arm,b,h,prior)
            if prior is None:prior=z
            if arm=='online':
                y=v.getfile(S/'step9'/f.name)['rows']['recent_fit_chain_roll_burst']
                assert y['events']==item['events'] and y['interrupted']==item['interrupted']
                assert all(item['row'][k]==y['row'][k]for k in ('D','A','N','all_A','all_D','turns','gpu_us','wire_bytes'))
            item['detail']=z['for_bound']
            item['prep']=z['oracle_preparations']
            rows[arm]=item
        except Exception:
            import traceback
            print("FAIL",arm,j['seed'],traceback.format_exc(),flush=True)
            raise
    v.emit(f,dict(tag=tag,rows=rows))
if __name__=='__main__':
    folder,which,n=sys.argv[1:]
    plan=json.loads((P/'protocol.json').read_bytes());arms=plan['arms']
    jobs=base.tasks(which)
    q=P/folder;q.mkdir(exist_ok=True)
    local=['run.py','offline.py','protocol.json']
    sources={f:v.digest(P/f)for f in local}
    trans={f:v.digest(S/f)for f in ['study.py','audit.py','policy.py','previous.py','elastic.py','rolling.py','history.py','rescue.py']}
    lock=q/'lock.json'
    v.stable(lock,dict(jobs=jobs,arms=arms,sources=sources,prior=trans,external=v.files(),cap=base.CAP))
    tag=v.digest(lock)
    args=[(ph,j,folder,arms,tag)for ph,j in jobs]
    print(tag,len(args),arms,flush=True)
    if n=='1':
        for x in args:one(x)
    else:v.pool(one,args,int(n))
