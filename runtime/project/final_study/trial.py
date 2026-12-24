"""Mechanism controls and matched placement sweeps. All output stays in this directory."""
import json,sys,hashlib,time,gzip,datetime,os,math
from pathlib import Path
from collections import Counter
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
CR=ROOT.parent/'study/chain_recovery'
sys.path.insert(0,str(CR))
import matched as m
from matched import d,decision,alljobs,phase,sha,read,result
from backup import serial_gap
RUN=ROOT/'runs'
GRID={'m05':(5,12,100),'m10':(10,12,100),'m20':(20,12,100),'m30':(30,12,100),'w06':(20,6,100),'w18':(20,18,100),'b050':(20,12,50),'b200':(20,12,200)}
PLACEMENT=['rank','spread','duration']
def endpoint(spans,lo,hi,rate,cap):
    """Longest extension whose old generated positions cost at most cap, never cut input spans."""
    left=math.floor(cap/rate)
    for a,b in spans:
        x=max(lo,a);y=min(hi,b)
        if x>=y:continue
        if y-x>left:return x+left
        left-=y-x
    return hi
def partial(Parent):
    class Progressive(Parent):
        # Suppression of stream activity based on permanent blockage is invalid with a repair path.
        barrier=False
        def optimise(self):
            super().optimise()
            if self.admit_q or not self.active:return
            mem,work,credit=self.inputs()
            if mem<=0 or work<=0:return
            eligible=(s for s in self.active.values()if s.sb is not None and self.available(s)
                         and s.kv>=s.ctx and s.id not in self.held and s.id not in self.sparse)
            for s in sorted(eligible,key=lambda s:(s.ctx,s.id)):
                prior=s.sb_len
                p=endpoint(self.spans[s.id],prior,s.ctx,self.rate,self.threshold)
                if not prior<p<s.ctx:continue
                assert self.price(s,s.ctx)==math.inf
                k=serial_gap(self.spans[s.id],prior,p)
                assert k*self.rate<=self.threshold<(k+1)*self.rate
                fee=self.price(s,p)
                if p-prior>mem or fee>work:continue
                h=next(iter(self.hosts(s,p)),None)
                if h is None:continue
                assert h.id==s.sb and not s.sb_busy
                before=self.mass
                if self.commit(s,h,p):
                    assert self.mass-before==p-prior and s.sb_busy
                    mem-=p-prior;work-=fee
                    if self.scoring():self.effort.update(steps=1,serial=k,paid=fee)
    return Progressive
def model(j,method,grid):
    pos,act=method.split('.')
    parent=m.placement(j,pos)
    if act=='old': cls=parent
    elif act=='only':cls=m.maintained(parent,False,True,False)
    elif act in ('keep','release','step'):
        cls=m.maintained(parent,True,act=='release',True)
        if act=='step':cls=partial(cls)
    else:raise ValueError(method)
    mem,work,link=GRID[grid]
    class Cell(cls):
        mem_pct=mem
        compute_pct=work
        speed=link
        def attach_group(self):
            super().attach_group()
            assert self.P['limit']==mem/100 and self.W['work_frac']==work/100 and self.speed==link
    return Cell
def check(z,base,grid):
    mem,work,link=GRID[grid]
    for k in ('N','seed','exits','timing_digest','digest'):assert z[k]==base[k],k
    assert [(x['host'],x['t'])for x in z['exits_detail']]==[(x['host'],x['t'])for x in base['exits_detail']]
    assert 0<=z['D']<=z['A']<=z['N'] and z['A']==z['U']+z['F']and z['D']<=z['E']
    assert z['peak']<=26000 and z['mean_mem']<=mem+1e-6 and z['held']==z['linked']+z['discarded']
    assert z['network_checks']>=z['counts'].get('stream_packets',0)
    assert abs(sum(a['pause']for a in z['pauses'])-z['seconds'])<1e-6
    for a in z['pauses']:assert a['pause']<=a['debit']+1e-7 and a['debit']<=a['limit']+1e-7 and a['finish']<=a['slack']+1e-7
    assert (z['mem'],z['work'],z['speed'])==(mem,work,link)
def run(j,method,grid,packet=None):
    if packet is not None:
        b,pred,baseline=packet
    else:
        a,b=m.cache_job(json.dumps(j,sort_keys=True));assert a==j
        baseline=m.ref(j)
        assert b[-1]==baseline['digest']
        if phase(j)=='later':pred={(i,t):y for i,t,y in m.get_later(j,'score')['pred']}
        else:pred=m.scores(j['seed'])
    with patch.object(decision,'scores',lambda seed:pred):
        z=d.runone(j,b,'base.full',model(j,method,grid))
    check(z,baseline or z,grid)
    z.update(method=method,grid=grid,protocol=sha(Path(__file__)))
    return z
def audit():
    import random
    gen=random.Random(708402)
    for i in range(4000):
        a=sorted(gen.sample(range(100),10))
        spans=list(zip(a[::2],a[1::2]));lo=gen.randrange(99);hi=gen.randrange(lo+1,101)
        r=gen.choice([.07675515,.1,.2,.25,.0625]);p=endpoint(spans,lo,hi,r,1.)
        assert p==max(q for q in range(lo,hi+1)if serial_gap(spans,lo,q)*r<=1.)
    print('4000 endpoint comparisons passed',flush=True)
def file(j,method,grid):return RUN/f"{j['seed']}-{grid}-{method}.json.gz"
def worker(task):
    j,method,grid=task
    dest=file(*task)
    if dest.exists():
        assert read(dest)['protocol']==sha(Path(__file__))
        return
    z=run(*task)
    m.persist(dest,z)
def sweep():
    js=alljobs()
    return [v for s in ['jpl','caltech','palo'] for v in sorted([j for j in js if phase(j)=='original'and j['site']==s],key=lambda j:hashlib.sha256(('HPDC-resource-grid-1/'+str(j['seed'])).encode()).digest())[:12]]
def protocol():
    out=ROOT/'plan.json'
    plan=dict(code=sha(Path(__file__)),development=alljobs(),sweep=sweep(),levels=GRID,
         compare='Default 180 development jobs. Compare duration.step against room (release), keep, old, clear. Both contenders use same new admission and receiver. Compare original vs adding only release at all 8 grid points by placement. No post hoc selection. No cloud or new holdout data.',
         grid_methods=[p+'.'+v for p in PLACEMENT for v in ['old','only']],
         outcomes='D,A per 10k sessions, timely share per exit with losses, GPU hours, network, memory, latency. Paired day blocks within panel. All sweep results descriptive. Compare signed differences without searching for a crossover.',
         sources={p.name:sha(p)for p in (CR/'matched.json',CR/'maintain.json',CR/'matched.py',CR/'maintain.py',CR/'common.py')})
    if not out.exists():
        with out.open('x')as f:json.dump(plan,f,sort_keys=True,indent=1)
    assert json.loads(out.read_bytes())==json.loads(json.dumps(plan))
    return plan
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='smoke':
        audit()
        for i,method,g in [(0,'duration.step','m20'),(0,'duration.only','m20'),(1,'rank.only','m30'),(2,'spread.old','b050')]:
            j=alljobs()[i];z=run(j,method,g)
            if method=='duration.only':m.compare(z,result(j,'clear'))
            print(method,g,z['N'],z['D'],z.get('changes'),flush=True)
    else:
        plan=protocol()
        queue=[(j,'duration.step','m20')for j in plan['development']]
        queue.extend((j,mode,grid) for grid in GRID for j in plan['sweep'] for mode in plan['grid_methods'] if grid!='m20' or mode in ('rank.only','spread.only'))
        queue=[task for task in queue if not file(*task).exists()]
        print('running',len(queue),'jobs',sha(ROOT/'plan.json'),flush=True)
        m.launch(worker,queue,int(sys.argv[2]) if len(sys.argv)>2 else 22)

