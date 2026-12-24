"""Blind replay of the locked cohort. Import both candidate implementations unchanged."""
import sys,os,json,gzip,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'joint27'))
import jrun as runner
from jrun import *
from freeze import seal,sha
import jproof,ftrack
from strict2 import weekend
Q=HERE;C=json.loads((Q/'freeze.json').read_bytes())
J=Q.parent/'joint27'
def build(j,a,pred):
    if a=='legacyload_load_marg':return ftrack.build(j,'lease_load_marg',pred)
    return jproof.build(j,a,pred)
def supply(j,k):
    t=v.t
    new=json.loads((Q/'bank.json').read_bytes());keys=[i for i,x in new]
    old=t.wl.d.load;original=old(t.wl.d.DATA/'agent.json')
    assert set(keys).isdisjoint(i for i,x in original)
    def load(p):return original+new if p==t.wl.d.DATA/'agent.json' else old(p)
    import datetime
    date=datetime.date.fromisoformat(j['day']);selected={str(date),str(date+datetime.timedelta(days=1))}
    def raw(site):
        return [x for x in weekend.raw(site) if x[0] in selected or datetime.date.fromisoformat(x[0]).weekday()<5]
    with patch.dict(t.wl.base.cfg0['sections'],transfer=dict(task_keys=keys)),patch.object(t.wl.d,'load',load),patch.object(t.wl.d,'records',raw):
        orig=t.d.clean_inputs(j)
    b,_=d.thin(j,orig,k);hosts=b[3]
    h=d.mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in hosts])
    fn=j['site']+'-'+j['day']+'.gz'
    info=next(z for z in json.loads((Q/'scores/lock.json').read_bytes())['samples']if z['file']==fn)
    assert sha(Q/'scores'/fn)==info['digest']
    visible=[(ts,u)for g,ts,te,m,u in hosts if ts<86400]
    assert visible==page.daymap(j['site'])[j['day']] and info['hosts']==len(visible)
    pred={(i,t):p for i,t,*p in d.read(Q/'scores'/fn)}
    assert set(pred)==set(h)
    return b,h,pred
def run(cfg):
    j,k,arms,dirname,lock=cfg
    out=Q/dirname/f"{j['seed']}-{k}-20.gz"
    if out.exists():assert d.read(out)['tag']==lock;return
    swap_table()
    b,h,pred=supply(j,k)
    rows={};ref=None
    grid=[20,*churn.plan['grid']['base'][1:]]
    with clocks(b),patch.object(d.base,'trace',audit_loan.trace),patch.dict(churn.plan['grid'],{'fixed':grid}):
        for arm in arms:
            audit={};flags={}
            def make():return d.watch(graphservice(fallback(runner.controller(j,arm,pred,flags,'testpanel'),b[0].Job,'off')),audit)
            x,z=d.simulate(j,b,h,'fixed',arm,ref,make)
            if ref is None:ref=z
            r=x['row'];assert len(flags)==r['N']
            for bit,item in enumerate(('A','D','A_drain','all_D')):
                assert sum(bool(m&(1<<bit))for m in flags.values())==r[item]
            x.update(why=z['why'],seal=z['seal'],audit=audit,mask=flags,diag=z.get('causes',[]))
            rows[arm]=x
    v.emit(out,dict(tag=lock,rows=rows))
def launch(dirname,arms,n):
    gridcheck()
    assert all(sha(Q.parent/name)==h for name,h in C['sources'].items())
    out=Q/dirname;out.mkdir(exist_ok=True)
    tasks=[(j,k)for k in (8,4)for _,j in C['tasks']]
    cfg=dict(arms=arms,tasks=tasks,sources={p:sha(Q/p)for p in ('bank.json','data.json','independent.py','sample-plan.json','freeze.json','testpanel.py','score.py','scores/lock.json')})
    seal(out/'lock.json',cfg)
    jobs=[(j,k,arms,dirname,sha(out/'lock.json'))for j,k in tasks if not (out/f"{j['seed']}-{k}-20.gz").is_file()]
    if n==1:
        for job in jobs:run(job)
    elif jobs:v.pool(run,jobs,n)
if __name__=='__main__':
    if sys.argv[1]=='preflight':
        gridcheck();swap_table()
        for _,j in C['tasks']:
            b,h,pred=supply(j,8);print(j['site'],j['day'],len(b[7]),len(h),flush=True)
    else:
        arms=C['arms'] if sys.argv[1]=='test' else sys.argv[3:]
        launch(sys.argv[1],arms,int(sys.argv[2]))
