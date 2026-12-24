"""Development-only attribution. None of the privileged arms is an online candidate."""
from ledger_probe import P,read,stage,base,v,small,simulate,setup,sys
from matrix import trials
from itertools import product
def variant(j,name):
    # First two letters: future Boolean eligibility, exact future ordering.
    bits,order=map(int,name[:2])
    parent=trials(j,('100' if order else '000')+name[2:])
    class Wrapper(parent):
        def permit_context(self,s,source,end):
            if bits:return source.dep<=self.now+300.
            if s.sb is not None:return True
            r=self.p(source)
            peers=[self.p(h)for h in self.live.values() if h.present and not h.leaving and h.prim]
            return bool(peers and r>0 and len(peers)*r>=sum(peers))
    return Wrapper
def work(arg):
    j,k,modes,tag=arg
    f=P/'notice'/f"{j['seed']}-{k}.gz"
    if f.exists():assert read(f)['tag']==tag;return
    b,h=stage(j,'dev',k);ref=None;r={}
    for mode in modes:
        d={}
        def make():return setup(variant(j,mode),d)
        t,z=simulate(j,b,h,'base',mode,ref,make)
        if ref is None:ref=z
        t['audit']=d;r[mode]=t
    if k==4:
        prev=read(P/'matrix'/f"{j['seed']}.gz")['rows']
        for m,a in [('00','000'),('11','100')]:
            assert prev[a]['detail']==r[m]['detail']
            for key in prev[a]['row']:
                if key!='arm':assert prev[a]['row'][key]==r[m]['row'][key]
        assert read(P/'dev'/f"{j['seed']}.gz")['rows']['immediate']['detail']==r['00early']['detail']
    v.emit(f,dict(tag=tag,rows=r))
def batch():
    jobs=small(base.tasks('panel'));q=P/'notice';q.mkdir(exist_ok=True)
    modes=['00','10','01','11','00early','10early']
    l=q/'lock.json'
    v.stable(l,dict(jobs=jobs,levels=[4,8],arms=modes,sources={a:v.digest(P/a)for a in ('plan.json','ledger_probe.py','matrix.py','notice.py','dev/lock.json','matrix/lock.json')},
        scope='Post hoc mechanism only. Development calendars and tasks only. Same 300s fixed gate, original two loads. Vary eligibility (risk or exact warning flag) and periodic ordering (risk or true exit time). Early rows remove periodic retries. Same setup and budgets. No retuning or new online selection. Compare 10-00, 01-00, 11-10, 10early-00early, 10early-10.'))
    v.pool(work,[(j,k,modes,v.digest(l)) for k in (8,4) for j in jobs],int(sys.argv[1]))
if __name__=='__main__':batch()
