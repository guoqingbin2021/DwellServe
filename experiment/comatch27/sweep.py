"""Paired Risk vs Load vs marginal recovery capacity, holding admission and depth fixed."""
from retain import *
from retain import DEPS as DEP
DEPS=DEP+['retain.py']
def build(j,a,pred):
    base=duration(make_live(j,'hazard',pred),'fixed')
    if a=='load':return base
    if a=='shadow':return optimize(base,'price')
    if a!='risk':raise ValueError(a)
    class Risk(base):
        def choose_live(self,s,exclude,stay):
            x=s.calls[s.k][0];claim=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not elastic.fits(h,s.id,claim):continue
                lag=self.queue(h)+(concurrent(x) if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                options.append(((lag>dt,self.p(h),n,lag,not here,h.id),h))
            return min(options,key=lambda a:a[0])[1] if options else None
    return Risk
