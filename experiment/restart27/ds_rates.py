from renew import *
import page_holdout as page
import profile_cost
from contextlib import ExitStack
def gridcheck():
    a=d.read(P/'fixed_batch.json')
    assert len(a)==18 and all(not err and same for base,b,dt,pairs in a for err,same in pairs)
    assert len(d.read(P/'rates.json'))==21
    assert all(all(z['logits'])and not z['raw_diff']and all(x==y for x,y in z['out'])for z in d.read(P/'cross.json'))
@lru_cache(1)
def curve():
    return {(b,p):median(dt[3:]) for p,b,dt in d.read(P/'rates.json')}
@lru_cache(50000)
def batched(b,p):
    assert 1<=b<=3
    p=min(11776,max(128,p))
    grid=[128,2048,4096,6144,8192,10240,11776]
    h=next(j for j in range(1,7)if grid[j]>=p)
    lo,hi=grid[h-1:h+1];u=(p-lo)/(hi-lo)
    return (1-u)*curve()[b,lo]+u*curve()[b,hi]+quote(1)*8/1e8
@lru_cache(50000)
def concurrent(n,p=0):
    return sum(billed(min(n-i,1024),p+i)*factor(min(n-i,1024),p+i) for i in range(0,n,1024))
@contextmanager
def clocks(b):
    with ExitStack()as stack:
        stack.enter_context(patch.object(b[2],'t_dec',batched))
        mix=profile_cost.mixed
        for m in list(sys.modules.values()):
            if m is not None and vars(m).get('mixed') is mix:stack.enter_context(patch.object(m,'mixed',concurrent))
        yield
def controller(j,a,pred,flags):
    if a in ('cold','full'):parent=advanced(j,a+'-fixed')
    elif a=='notice':
        from boundary import make_branch
        parent=make_branch(j,'notice30-turn')
    else:parent=policy(j,a,pred)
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
def run(t):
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
    with clocks(b):
        for arm in arms:
            audit={};flags={}
            def make():return d.watch(controller(j,arm,pred,flags),audit)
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
    v.stable(path,dict(arms=arms,tasks=jobs,sources={f:v.digest(P/f)for f in ['profile.json','fast.py','loan.py','durable.py','sealed.py','boundary.py','renew.py','fixed_batch.py','rates.py','rates.json','fixed_batch.json','cross.json',Path(__file__).name]}))
    seq=[(j,k,arms,folder,v.digest(path))for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
