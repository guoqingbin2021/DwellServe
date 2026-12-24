"""Online, per-turn conditional remaining-service estimator and budget price.
Uses only completed turns and observed rate, never the active call's target length."""
from ds_rates import *
from bisect import bisect_right
from collections import defaultdict
from time import perf_counter_ns
@lru_cache(250000)
def tariff(lo,hi):
    return sum(billed(n,p)*max(1.15,factor(n,p)) for p,n in ((p,min(1024,hi-p)) for p in range(lo,hi,1024)))
@lru_cache(150000)
def limit(start,ctx,bins):
    # Largest prefix reachable by deadline. Interpolate down to a 128-position grid.
    left=bins*.02
    p=start
    while p<min(12000,ctx+TURN):
        if tariff(p,p+1024)<=left:
            left-=tariff(p,p+1024);p+=1024
        else:
            return p+max(k for k in range(0,1024,128)if k==0 or tariff(p,p+k)<=left)
    return p
def make_live(j,a,pred):
    parent=policy(j,'score_blind_hold',pred)
    class Duration(parent):
        def attach_group(self):
            super().attach_group()
            # Pseudocounts prevent a zero denominator in the first active minute.
            self.age_bins=Counter({1:1,2:1,4:1,8:1,16:1,32:1,47:1})
            self.survival=None;self.lookup={};self.throttle={};self.secs=Counter()
            self.clock_total=0;self.clock_hits=0
        def on_gend(self,i,ep):
            s=self.S[i]
            if s.state=='gen' and s.epoch==ep and self.now>=s.gen_end-1.e-8 and not s.hit:
                length=s.ctx-self.since.get(i,s.ctx)+s.gen_o
                self.age_bins[max(1,min(47,math.ceil(length/64)))]+=1
                self.survival=None
            return super().on_gend(i,ep)
        def horizon(self,n,m):
            # E[min(L-n,m-n) | L>n] from the empirical survivor function.
            if self.survival is None:
                val=[0.]*49;total=0
                for q in range(46,-1,-1):
                    total+=self.age_bins[q+1]
                    val[q]=val[q+1]+64*total
                self.survival=val
            def integral(x):
                q,r=divmod(max(0,min(3000,x)),64)
                return self.survival[q]*(1.-r/64)+self.survival[q+1]*r/64
            if n>=m or n>=3000:return 0.
            return (integral(n)-integral(m))/max(1.,integral(n)-integral(n+1))
        def value(self,s,rho):
            if s.state!='gen' or s.id not in self.steps or s.sb_busy or s.id in self.deferred or s.host not in self.live or s.rec is not None:return
            if self.throttle.get((s.id,s.k),0)>self.now or self.H[s.host].leaving:return
            dt=self.steps[s.id];n=max(0,int((self.now-s.gen_start)/dt))
            k=math.floor(self.admission_slack(s)/.02-max(self.delays)/.02)
            if k<3 or n>=3000:return
            cur=s.ctx+n
            have=limit(s.sb_len,s.ctx,k)
            if have>=cur+128:return
            # Evaluate the shortest sufficient option, one additional service block, and full prompt.
            hi=s.ctx//128*128;lo=0
            while lo<hi:
                mid=((lo+hi)//256)*128
                if limit(mid,s.ctx,k)<cur+128:lo=mid+128
                else:hi=mid
            first=min(s.ctx,(lo+511)//512*512)
            best=None
            for p in sorted({first,min(s.ctx,first+1024),s.ctx} if a!='whole' else {s.ctx}):
                if p<=s.sb_len:continue
                cost=tariff(s.sb_len,p)
                until=min(TURN,limit(p,s.ctx,k)-s.ctx)
                if until<=n:continue
                before=max(n+math.ceil(cost/dt),have-s.ctx)
                benefit=dt*(self.horizon(n,until)-self.horizon(n,before))
                if benefit<=0:continue
                v=benefit*rho-cost*self.fee
                if v>0 and (best is None or v>best[0]):best=(v,p,cost)
            if best:return best
        def optimise(self):
            if not self.active:return
            t=perf_counter_ns()
            self.threshold_risk=0.
            self.retired.clear()
            # Fractional credit utilisation prices a second of protection. At high depletion,
            # protect only intervals with a longer expected lifetime per unit of reserved work.
            u=self.gpu_us/max(1,3068456*self.credit_n)
            self.fee=min(80.,2./max(.015,1.-u))
            vals={h.id:self.p(h)for h in self.live.values()if h.prim and not h.leaving}
            mean=sum(vals.values())/max(1,len(vals))
            todo=[]
            for s in self.active.values():
                if s.host not in vals:continue
                rho=vals[s.host]/max(1e-8,mean)
                if a=='blind':rho=1.
                elif a=='soft':rho=.5+.5*rho
                item=self.value(s,rho)
                if item:
                    score,p,cost=item
                    todo.append((-score/cost,s.id,p))
            for _,i,p in sorted(todo):
                old=self.gpu_us;s=self.S[i]
                self.propose_log(s,p)
                if self.gpu_us==old:self.throttle[s.id,s.k]=self.now+3.
            self.clock_total+=perf_counter_ns()-t;self.clock_hits+=1
        def summary(self,*args):
            z=super().summary(*args)
            self.seal['sched_us']=self.clock_total/1e3
            self.seal['sched_hits']=self.clock_hits
            return z
    return Duration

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
    v.stable(path,dict(arms=arms,tasks=jobs,sources={f:v.digest(P/f)for f in ['profile.json','fast.py','loan.py','durable.py','sealed.py','boundary.py','renew.py','fixed_batch.py','rates.py','ds_rates.py','duration.py','rates.json','fixed_batch.json','cross.json',Path(__file__).name]}))
    seq=[(j,k,arms,folder,v.digest(path))for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
