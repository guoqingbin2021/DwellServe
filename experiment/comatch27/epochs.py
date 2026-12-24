"""Price remaining useful decoded positions by historical survival and the lifetime of the current context."""
from lean import *
Q=P.parent/'comatch27'
from epochfit import cell,key
DEPS=['curves.gz','epochfit.py']
@lru_cache(1)
def curves():return d.read(Q/'curves.gz')['table']
@lru_cache(None)
def histogram(c,q):
    p=curves()
    for i in (3,2,1,0):
        hit=p.get(key(c[:i],q))
        if hit:return hit
def curve_at(z,i):
    if i<=0:return z[0]
    if i>=3072:return z[-1]
    h,j=divmod(i,64)
    return z[h]+(z[h+1]-z[h])*j/64
def duration(parent,mode):
    class Active(parent):
        def attach_group(self):
            super().attach_group()
            self.cells={};self.sample=None
        def value(self,s,rho):
            if s.state!='gen'or s.id not in self.steps:return
            dt=self.steps[s.id];n=max(0,int((self.now-s.gen_start)/dt))
            if n>=3000:return
            k=s.id,s.k
            if k not in self.cells:
                x=s.calls[s.k][0];last=s.calls[s.k-1][1] if s.k else 0
                self.cells[k]=cell(x,last,s.k)
            self.sample=histogram(self.cells[k],(n//64)*64)
            assert self.sample is not None
            self.end_cap=9000-s.ctx
            if mode=='within':return super().value(s,rho)
            if s.sb_busy or s.id in self.deferred or s.host not in self.live or s.rec is not None:return
            if self.throttle.get(k,0)>self.now or self.H[s.host].leaving:return
            t=math.floor((self.admission_slack(s)-max(self.delays))/.02)
            if t<3:return
            have=limit(s.sb_len,s.ctx,t)-s.ctx
            if have>=n+128:return
            # Credited only for a deadline reachable during this turn.
            if limit(s.ctx,s.ctx,t)-s.ctx<=n:return
            lo,hi=0,math.ceil(s.ctx/128)
            while lo<hi:
                m=(lo+hi)//2
                if limit(m*128,s.ctx,t)<s.ctx+n+128:lo=m+1
                else:hi=m
            first=min(s.ctx,math.ceil(lo/4)*512);best=None
            oldf=self.reuse(s.sb_len,s.ctx)
            for p in (sorted({first,min(first+1024,s.ctx),s.ctx}) if mode!='fixed' else (s.ctx,)):
                if p<=s.sb_len:continue
                cost=tariff(s.sb_len,p)
                end=min(TURN,limit(p,s.ctx,t)-s.ctx)
                ell=max(n+math.ceil(cost/dt),have)
                if end<=ell:continue
                span=self.horizon(n,end)-self.horizon(n,ell)
                value=dt*(span+max(0.,self.reuse(p,s.ctx)-oldf))*rho-cost*self.fee
                if value>0 and (best is None or best[0]<value):best=value,p,cost
            return best
        def reuse(self,p,x):
            if self.end_cap<=0:return 0.
            # 0.5 seconds approximates slack after typical prefill and notification.
            return curve_at(self.sample[2],min(self.end_cap,limit(p,x,25)-x))
        def horizon(self,n,m):
            if m<=n:return 0.
            _,z,_=self.sample
            return curve_at(z,n)-curve_at(z,m)
    return Active
def build(j,a,pred):
    assert a in ('within','ahead','fixed')
    return duration(make_live(j,'hazard',pred),a)
