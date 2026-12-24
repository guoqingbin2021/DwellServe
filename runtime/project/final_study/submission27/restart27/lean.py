"""Calibrated, joint graph and log replay service. Reused calendars only."""
from opportunity_log import *
from ds_rates import concurrent
import profile_cost
import audit_loan
from contextlib import ExitStack
def gridcheck():
    rr=d.read(P/'live_checks.json')
    assert len(rr)==24 and all(not v['err']and v['logits']and v['token'][0]==v['token'][1]for v in rr)
    assert len(d.read(P/'graph_rates.json'))==19
    f=d.read(P/'varlen.json')
    assert len(f)==14 and all(not err and ok for t in f for err,ok,*rest in t['checks'])
@lru_cache(None)
def curve():return {(b,n):median(dt[3:])for n,b,dt,_ in d.read(P/'graph_rates.json')}
@lru_cache(50000)
def batched(b,p):
    assert 1<=b<=3
    grid=[128,2048,4096,6144,8192]+([10240,11776]if b<3 else[])
    p=min(12000 if b<3 else 8667,max(128,p))
    h=next((j for j in range(1,len(grid)) if grid[j]>=p),len(grid)-1)
    lo,hi=grid[h-1:h+1];u=(p-lo)/(hi-lo)
    return (1-u)*curve()[b,lo]+u*curve()[b,hi]+b*quote(1)*8/1e8
@contextmanager
def clocks(b):
    with ExitStack()as stack:
        stack.enter_context(patch.object(b[2],'t_dec',batched))
        mix=profile_cost.mixed
        for m in list(sys.modules.values()):
            if m is not None and vars(m).get('mixed') is mix:stack.enter_context(patch.object(m,'mixed',concurrent))
        yield
def graphservice(parent):
    class Replay(parent):
        def rate_for(self,s):
            h=self.H[s.host]
            # As in the original engine, commit the active batch's rate for the turn.
            # Use *reserved* positions of concurrently decoding sessions to account for growth.
            ids=[i for i in h.prim if i!=s.id and self.S[i].state=='gen']
            assert len(ids)==h.ngen
            n=len(ids)+1
            claim=sum(h.prim[i]-512 for i in ids+[s.id])
            assert 0<claim<=26000
            avg=math.ceil(claim/n)
            return lambda b,p:batched(b,avg if n==b else p)
        def start_gen(self,s):
            with patch.object(self.g,'t_dec',self.rate_for(s)):
                return super().start_gen(s)
        def resume_gen(self,s):
            with patch.object(self.g,'t_dec',self.rate_for(s)):
                return super().resume_gen(s)
    return Replay

def controller(j,a,pred,flags):
    if a in ('cold','full'):parent=advanced(j,a+'-fixed')
    elif a=='notice':
        from boundary import make_branch
        parent=make_branch(j,'notice30-turn')
    elif a.startswith('score_'):parent=policy(j,a,pred)
    else:parent=make_live(j,a,pred)
    class Measured(page.paired(parent,flags)):
        def attach_group(self):
            super().attach_group()
            assert self.g.t_pre is billed and self.g.t_dec is batched
            self.bucket=Counter()
        def start_gen(self,s):
            h=self.H[s.host]
            self.bucket[h.ngen+1]+=1
            return super().start_gen(s)
        def summary(self,*a):
            z=super().summary(*a)
            # Sender and receiver token messages charged pessimistically even for local ID reuse.
            w=sum(quote(x)+quote(1)*o for s in self.S.values() for x,o,*_ in s.calls)
            total=w+self.seal['id_wire']+self.seal['recovery_wire']
            assert self.wire==0 and total<=self.credit_n*96561068
            self.seal.update(ids_all=total,forward_id=w)
            self.seal.update({f'batch{n}':k for n,k in self.bucket.items()})
            return z
    return Measured

@lru_cache(1)
def swap_table():
    import sealed
    coverage=d.read(P/'prefill_checks.json')
    assert len(coverage)==8 and all(not diff and ok for n,diff,ok in coverage)
    speed=d.read(P/'broadcast_rates.json')
    assert len(speed)==42
    sealed.profile().update({(p,n):median(dt[1:])for p,n,dt in speed})
    for f in (sealed.cost,billed,tariff,limit,concurrent):f.cache_clear()
    assert abs(billed(1024,6144)-0.2607407-quote(1024)*8/1e8)<1e-6
def run(t):
    swap_table()
    j,k,arms,folder,tag=t
    file=P/folder/f"{j['seed']}-{k}.gz"
    if file.exists():assert d.read(file)['tag']==tag;return
    if folder.startswith('repeat'):
        raw,_=page.new.fresh(j);b,_=d.thin(j,raw,k)
        h=d.mod.refresh(j,[(g,t,None,m,u)for g,t,end,m,u in b[3]])
        src=d.read(P.parent/'target27/memory'/file.name)['rows']
    else:
        b,h=d.stage(j,'dev',k)
        src=d.read(P.parent/'target27/origin'/file.name)['rows']
    pred=page.checked(j,b,h)
    rows={};ref=None
    with clocks(b),patch.object(d.base,"trace",audit_loan.trace):
        for arm in arms:
            audit={};flags={}
            def make():return d.watch(graphservice(fallback(controller(j,arm.split('-')[0],pred,flags),b[0].Job,arm.split('-')[1])),audit)
            x,z=d.simulate(j,b,h,'base',arm,ref,make)
            if ref is None:ref=z
            old=next(iter(src.values()))['row']
            for key in ['N','turns','digest','timing']:assert x['row'][key]==old[key],key
            assert len(flags)==x['row']['N']
            for i,key in enumerate(('A','D','A_drain','all_D')):
                assert sum(bool(v&(1<<i))for v in flags.values())==x['row'][key],(i,key)
            x.update(seal=z['seal'],audit=audit,mask=flags)
            rows[arm]=x
    v.emit(file,dict(tag=tag,rows=rows))
def launch(folder,arms,n):
    gridcheck()
    q=P/folder;q.mkdir(exist_ok=True)
    jobs=[(j,k)for k in [8,4]for j in d.panel()]
    if folder.startswith('repeat'):
        selected={(j['site'],j['day']) for j in d.panel()}
        jobs=[(j,k)for k in [8,4]for phase,j in page.new.heldout()if (j['site'],j['day'])in selected]
    if folder.startswith('tmp'):jobs=jobs[:1]
    path=q/'lock.json'
    v.stable(path,dict(arms=arms,tasks=jobs,sources={f:v.digest(P/f)for f in ['profile.json','fast.py','loan.py','durable.py','sealed.py','boundary.py','renew.py','fixed_batch.py','rates.py','ds_rates.py','duration.py','audit_loan.py','ds_compare.py','opportunity_log.py','live.py','broadcast_rates.json','prefill_checks.json','broadcast.py','varlen.py','varlen.json','capture.py','live_checks.json','graph_rates.json','rates.json','fixed_batch.json','cross.json',Path(__file__).name]}))
    seq=[(j,k,arms,folder,v.digest(path))for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
