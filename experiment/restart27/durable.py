from loan import *
import sealed as trial
from profile_cost import factor
def quote(n):return 2*(4*n+64)
@lru_cache(200000)
def billed(n,pos=0):
    if n<=0:return 0.
    if n>1024:return sum(billed(min(n-i,1024),pos+i)for i in range(0,n,1024))
    return cost(n,pos)+quote(n)*8/1e8
def advanced(j,arm):
    kind,flex=arm.split('-')
    old=trial.model(j,kind)
    class Lease(old):
        def attach_group(self):
            super().attach_group()
            self.g.t_pre=billed;self.g.t_replay.cache_clear()
            self.gate=False;self.blocked=set();self.track={}
        def price(self,s,end):
            if self.author!=s.id:return math.inf
            fee=0.;wire=0
            for p,n,_ in self.edges(s,s.sb_len,end):
                fee+=billed(n,p)*max(1+self.W['beta_pre'],factor(n,p));wire+=quote(n)
            return fee if self.fits(math.ceil(fee*1e6),wire+self.seal['id_wire']) else math.inf
        def commit(self,s,h,p):
            old=s.sb_len
            ans=super().commit(s,h,p)
            if ans:
                self.seal['id_wire']+=sum(quote(n)for _,n,_ in self.edges(s,old,p))
                assert self.fits(0,self.seal['id_wire'])
            return ans
        def push(self,t,kind,a,b=None):
            if kind=='chunk' and hasattr(self,'seal'):
                j,n=b
                if j.kind in ('rec','delta','lazy'):self.seal['recovery_wire']+=quote(n)
            return super().push(t,kind,a,b)
        def drop_sb(self,s):
            if s.sb is not None and s.state=='gen' and s.host in self.live:
                self.blocked.add((s.id,s.k))
            return super().drop_sb(s)
        def plan(self,s):
            if kind in ('cold','full','min','risk'):return super().plan(s)
            if s.state!='gen'or s.host not in self.live or s.id in self.deferred or self.H[s.host].leaving or s.rec is not None or s.sb_busy:return
            if (s.id,s.k) in self.blocked:return
            # Bound current demand by elapsed decode steps and a horizon; never look ahead at the output length.
            dt=self.steps.get(s.id)
            if not dt:return
            end=min(12000,s.ctx+min(TURN,math.ceil((self.now-s.gen_start)/dt)+256))
            slack=self.admission_slack(s)-max(self.delays)
            if slack<=0:return
            if kind in ('flat','guard'):return s.ctx if s.ctx>s.sb_len else None
            # Find the first sufficient committed block under concurrent prefill.
            l=0;r=s.ctx//128
            def eta(pos):return sum(billed(n,p)*factor(n,p)for p,n,_ in self.edges(s,pos,end))
            while l<r:
                m=(l+r)//2
                if eta(m*128)<=slack:r=m
                else:l=m+1
            if l*128<=s.sb_len:return
            # Amortise the launch tax over the next full tile group, capping at the local prompt.
            return min(s.ctx//128*128,((128*l+511)//512)*512)
        def rank(self,s,p):
            if kind in ('cold','full','min','risk'):return super().rank(s,p)
            return (s.sb is None,-self.p(self.H[s.host]) if kind in ('guard','soft') else 0,p-s.sb_len,s.id)
        def propose_log(self,s,p):
            if kind in ('cold','full','min','risk'):return super().propose_log(s,p)
            new=s.sb is None;inc=p-s.sb_len+512*new
            mem,work,credit=self.inputs()
            if (new and not credit)or inc>mem:return
            self.author=s.id
            try:
                fee=self.price(s,p)
                if fee>work:return
                if kind in ('guard','soft') and new:
                    # Save credit for calls exposed to above-average risk as utilization rises.
                    if self.p(self.H[s.host])<self.floor_risk:return
                best=None;target=None
                for r in self.live.values() if new else [self.H[s.sb]]:
                    if r.id==s.host or r.gone or r.leaving or not r.present or s.id in r.prim or len(r.prim)>=3:continue
                    if self.free(r,False)<inc:continue
                    need=self.since[s.id]+TURN+EXTRA
                    if not physical(r,s.id,need):continue
                    tied=any(self.S[i].host==s.host for i in r.sb if i!=s.id)
                    key=(tied,len(r.prim)>=2,not elastic.fits(r,s.id,need),self.queue(r)>.1,len(r.sb),r.ngen,-self.free(r,False),r.id)
                    if best is None or key<best:best=key;target=r
                if target and self.commit(s,target,p):
                    self.seal['paid']+=1;self.seal['new']+=int(new)
            finally:self.author=None
        def optimise(self):
            if kind in ('guard','soft') and self.active:
                risks=sorted(self.p(h)for h in self.live.values()if h.prim and not h.leaving)
                self.floor_risk=sum(risks)/max(1,len(risks))
            return super().optimise()
        def summary(self,*a):
            r=super().summary(*a)
            assert self.seal['id_wire']+self.seal['recovery_wire']<=self.credit_n*96561068
            return r
    return conditional(Lease,flex=='turn')

def run(t):
    j,k,arms,folder,tag=t
    file=P/folder/f"{j['seed']}-{k}.gz"
    if file.exists():assert d.read(file)['tag']==tag;return
    b,h=d.stage(j,'dev',k)
    rows={};ref=None
    with device(b):
        for arm in arms:
            audit={}
            def make():return d.watch(advanced(j,arm),audit)
            x,z=d.simulate(j,b,h,'base',arm,ref,make)
            if ref is None:ref=z
            x.update(seal=z['seal'],audit=audit)
            rows[arm]=x
            if folder.startswith('tmp'):
                print(arm,{q:x['row'][q]for q in 'N D A A_drain onsite loss within gpu_us mean_mem'.split()},z['seal'])
    v.emit(file,dict(tag=tag,rows=rows))
def launch(folder,arms,n):
    q=P/folder;q.mkdir(exist_ok=True)
    jobs=[(j,k)for k in [8,4]for j in d.panel()]
    if folder.startswith('tmp'):jobs=jobs[:1]
    path=q/'lock.json'
    v.stable(path,dict(arms=arms,tasks=jobs,sources={f:v.digest(P/f)for f in ['profile.json','fast.py','loan.py','sealed.py',Path(__file__).name]}))
    seq=[(j,k,arms,folder,v.digest(path))for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
