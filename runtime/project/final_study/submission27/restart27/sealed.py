"""Online token-log recovery experiment, in the archived event engine. No oracle calls."""
from pathlib import Path
import sys,json,math,gzip,os
from functools import lru_cache
from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'target27'))
import driver as d
from profile_cost import factor
from statistics import median
v=d.v
@lru_cache(None)
def profile():
    return {(p,max(128,k)):median(dt[1:]) for p,k,dt in json.loads((P/'profile.json').read_text())}
@lru_cache(200000)
def cost(n,pos=0):
    if n<=0:return 0.
    if n>1024:return sum(cost(min(1024,n-i),pos+i)for i in range(0,n,1024))
    p=pos//128*128
    c=min(1152,((n+pos-p+127)//128)*128)
    sizes=(128,256,384,512,768,1024,1152)
    def col(i):
        j=next(q for q in sizes if q>=c)
        if c==j:return profile()[i,j]
        u=sizes[sizes.index(j)-1]
        return profile()[i,u]+(c-u)/(j-u)*(profile()[i,j]-profile()[i,u])
    i=min(8192,p//2048*2048)
    return col(i)+(p-i)/2048*(col(i+2048)-col(i))
@contextmanager
def device(b):
    g=b[2];old=g.t_dec
    def decode(batch,p):
        return max(old(batch,p),cost(1,p//128*128))
    with patch.object(g,'t_pre',cost),patch.object(g,'t_dec',decode):
        from contextlib import ExitStack
        import profile_cost
        @lru_cache(100000)
        def concurrent(n,p=0):
            return sum(cost(min(1024,n-i),p+i)*factor(min(1024,n-i),p+i)for i in range(0,n,1024))
        with ExitStack() as st:
            mix=profile_cost.mixed
            for m in list(sys.modules.values()):
                if m is not None and vars(m).get('mixed') is mix:st.enter_context(patch.object(m,'mixed',concurrent))
            yield
def model(j,arm):
    parent=d.mod.make(j,'prior','online')
    class Sealed(parent):
        def attach_group(self):
            super().attach_group()
            self.g.t_pre=cost;self.g.t_replay.cache_clear()
            self.author=None;self.seal=Counter();self.close_mode='off'
        def begin_copy(self,s):return
        def select_size(self,s):return 0
        def insure(self,s):return
        def edges(self,s,lo,hi):
            for p in range(lo,hi,1024):yield p,min(1024,hi-p),False
        def session_lost(self,s,h):
            ans=super().session_lost(s,h)
            e=self.frozen.pop(s.id,None)
            self.trailer.pop(s.id,None)
            if e:
                assert e[2]==0 and e[0]+e[1]==s.ctx
                self.seal['tokens']+=e[1]
            return ans
        def price(self,s,end):
            if self.author!=s.id:return math.inf
            fee=sum(cost(n,p)*max(1+self.W['beta_pre'],factor(n,p))for p,n,_ in self.edges(s,s.sb_len,end))
            return fee if self.fits(math.ceil(fee*1e6)) else math.inf
        def commit(self,s,h,p):
            if self.author!=s.id:return False
            return super().commit(s,h,p)
        def plan(self,s):
            if s.state!='gen' or s.sb_busy or s.host not in self.live or s.id in self.deferred or s.rec is not None:return
            if self.H[s.host].leaving:return
            if arm=='full':return s.ctx
            slack=self.admission_slack(s)-max(self.delays)
            if slack<=0:return
            # Future-independent output horizon. Only sealed 128-position prefixes can be prepared.
            end=min(12000,s.ctx+512)
            l=0;r=s.ctx//128
            while l<r:
                m=(l+r)//2
                if cost(end-128*m,128*m)*1.15<=slack:r=m
                else:l=m+1
            return l*128
        def rank(self,s,p):
            return (s.sb is None, -self.p(self.H[s.host]) if arm=='risk' else 0,p-s.sb_len,s.id)
        def propose_log(self,s,p):
            new=s.sb is None;inc=p-s.sb_len+512*new
            mem,work,credit=self.inputs()
            if (new and not credit)or inc>mem:return
            self.author=s.id
            try:
                if self.price(s,p)>work:return
                opts=[r for r in self.hosts(s,p) if r.id!=s.host and self.free(r,False)>=inc and (new or r.id==s.sb)]
                dest=min(opts,key=lambda h:(len(h.prim),h.ngen,self.queue(h),len(h.sb),h.id),default=None)
                if dest and self.commit(s,dest,p):
                    self.seal['paid']+=1
                    self.seal['new']+=int(new)
            finally:self.author=None
        def optimise(self):
            if arm=='cold' or not self.active:return
            req=[]
            for s in self.active.values():
                n=self.plan(s)
                if n and n>s.sb_len:req.append((self.rank(s,n),s,n))
            for _,s,p in sorted(req):self.propose_log(s,p)
        def summary(self,*a):
            z=super().summary(*a)
            z['seal']=self.seal
            return z
    return Sealed
def run(t):
    j,k,arms,folder,tag=t
    file=P/folder/f"{j['seed']}-{k}.gz"
    if file.exists():assert d.read(file)['tag']==tag;return
    b,h=d.stage(j,'dev',k)
    rows={};ref=None
    with device(b):
        for arm in arms:
            audit={}
            def make():return d.watch(model(j,arm),audit)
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
    v.stable(path,dict(arms=arms,tasks=jobs,sources={f:v.digest(P/f)for f in ['profile.json','fast.py',Path(__file__).name]}))
    seq=[(j,k,arms,folder,v.digest(path))for j,k in jobs]
    if n==1:
        for a in seq:run(a)
    else:v.pool(run,seq,n)
if __name__=='__main__':launch(sys.argv[1],sys.argv[3:],int(sys.argv[2]))
