"""Placement-only controller. The accounting unit is an estimated pair-second."""
import math
from collections import Counter
from time import perf_counter
from trials import Opportunity

FRACTION = .5
METHODS = ('spread','floor','greedy','noslot','dual')
def edges(points):
    """Lower convex envelope of finite (cost, risk score) alternatives per arrival."""
    hull=[]
    for c,r in sorted(points):
        if hull and (c==hull[-1][0] or r>=hull[-1][1]):
            continue
        while len(hull)>1:
            a,b=hull[-2]; x,y=hull[-1]
            if (b-y)*(c-x) > (y-r)*(x-a): break
            hull.pop()
        hull.append((c,r))
    return [(y-x,a-b) for (x,a),(y,b) in zip(hull,hull[1:])]

def fit(increments, fraction=FRACTION):
    """Exact fractional frontier for a fixed log of menus. No future event labels."""
    assert 0 < fraction < 1
    order=sorted(increments,key=lambda e:e[1]/e[0],reverse=True)
    cap=math.fsum(c for c,g in order)*fraction
    used=value=price=0.
    for c,g in order:
        assert c>0 and g>0
        price=g/c
        if used+c>=cap:
            value+=(cap-used)*price
            break
        used+=c;value+=g
    dual=cap*price+math.fsum(max(0,g-price*c) for c,g in order)
    assert math.isclose(value,dual,abs_tol=1e-9)
    return dict(price=price,segments=len(order),budget=cap,fractional_gain=value,upper=dual)

def overlap(a,b):
    # Five age-conditional quantiles per session, independent approximation.
    return sum(min(i,j) for i in a for j in b)/(len(a)*len(b))

class Router:
    def __init__(self,method,price,calibrated=False,training=False):
        assert method in METHODS
        self.method=method
        self.price=0. if method=='greedy' else price
        self.calibrated=calibrated
        self.training=training
        self.count=Counter()
        self.cash=0.
        self.log=[]
        self.times=[]

    def pick(self,m,s,need,exclude):
        tic=perf_counter()
        m.places+=1
        opt=[h for h in m.live.values() if h.present and not h.leaving and h.id not in exclude
             and s.id not in h.sb and m.free(h,True)>=need]
        if not opt:return None
        x=s.calls[0][0]
        life=m.resid_life_samples(s)
        base=m.g.t_replay(x)
        if self.calibrated:
            from profile_cost import mixed
            busy=mixed(x)
        else:busy=base*(1+m.W['beta_pre'])
        slack=m.W['slo']-(m.now-s.t0)
        rows=[]
        for h in opt:
            q=Opportunity.queue(m,h)
            t=q+(busy if h.ngen else base)
            r=m.match(h,life,0.)
            rows.append((t>slack,len(h.prim),r,t,h.id,q,h))
        if self.method=='spread':
            # Simple control: count first, then departure probability and finish time.
            return self.finish(m,min(rows,key=lambda a:a[1:5])[-1],tic)
        infeasible=all(z[0] for z in rows)
        choices=[]
        for late,_,r,t,key,q,h in rows:
            if late and not infeasible: continue
            c=sum(overlap(life,m.resid_life_samples(m.S[i])) for i in h.prim if i in m.active)
            lost=0. if self.method=='noslot' else Opportunity.value_lost(m,h,need,q)
            choices.append((c,r+lost,t,key,h))
        lo=min(choices,key=lambda a:a[:4])
        best=min(choices,key=lambda a:(a[1],a[0],a[2],a[3]))
        allowance=FRACTION*(best[0]-lo[0])
        self.cash+=allowance
        if self.training:self.log.extend(edges([a[:2] for a in choices]))
        if self.method=='floor':win=lo
        else:
            def rank(a):return (a[1]+self.price*a[0],a[0],a[2],a[3])
            win=min((a for a in choices if a[0]-lo[0]<=self.cash),key=rank)
            self.count['budget_binds']+=int(win!=min(choices,key=rank))
        used=win[0]-lo[0]
        self.cash-=used
        assert self.cash>=0 and 0<=used<=2*allowance
        self.count.update(decisions=1,offers=int(allowance>0),spend=int(used>0),
                          allowance=allowance,used=used,minimum=lo[0],gain=lo[1]-win[1],
                          no_feasible=int(infeasible))
        return self.finish(m,win[-1],tic)

    def finish(self,m,h,tic):
        if m.scoring():self.times.append(1000*(perf_counter()-tic))
        return h

    def stats(self):
        import numpy as np
        assert abs(self.count['allowance']-self.count['used']-self.cash)<1e-6
        return dict(self.count,remaining=self.cash,p99_ms=float(np.quantile(self.times,.99)) if self.times else None)

