"""For each legal primary, integrate lost promotion slots as requests grow.
The incoming context size and the current claims are observable at the decision."""
from ftrack import *
from ftrack import DEPS as D
DEPS=D+['ftrack.py']
def marginal(cls,mode):
    class Placement(cls):
        def choose_live(self,s,exclude,stay):
            x=s.calls[s.k][0];size=x+TURN+EXTRA
            budget=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            opts=[];fresh=stay is None
            nominal=self.g.t_replay(x)
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not elastic.fits(h,s.id,size):continue
                lag=self.queue(h)+(concurrent(x) if h.ngen else nominal)
                if s.id==self.overtaking and lag>budget:continue
                room=26000-sum(h.prim.values())+h.prim.get(s.id,0)
                w=self.p(h);hit=0.;live=0.;gap=room-size
                # An admission may remove a promotion immediately or when either
                # occupant next grows. Integrate over one turn of additional growth.
                def ok(z):return min(1.,max(0.,z/TURN))
                for i,m in h.sb.items():
                    a=self.S[i]
                    if a.host not in self.live or a.state!='gen' or i not in self.since:continue
                    req=self.since[i]+TURN+EXTRA
                    if room<req or self.admission_slack(a)<=max(self.delays):continue
                    # Full protection against a single primary joining a free receiver.
                    before=1 if not n else ok(room-req)
                    after=1 if not n else ok(gap-req)
                    if mode=='cross' and n:
                        before=1.;after=float(gap-req>=TURN)
                    hit+=self.p(self.H[a.host])*(before-after)
                # A second generator increases the chance of a nontrivial prefill delay.
                # A scarce new primary may have to compete for a standby on its peer.
                if n:
                    for i in h.prim:
                        if i!=s.id and self.S[i].state=='gen':live+=1.
                deadline=lag>budget
                cost=w+hit
                if mode=='cross':
                    key=(deadline,cost*(1+live),n,lag)
                elif mode=='spread':
                    key=(deadline,n,cost,lag)
                elif mode=='slack':
                    # Keep a full notification and one replay quantum available after TTFT.
                    key=(deadline,lag+max(self.delays)+tariff(0,1024)>budget,n,cost,lag)
                elif mode=='surplus':
                    key=(deadline,lag+max(self.delays)>budget,cost*(1+n),lag)
                else:raise ValueError(mode)
                opts.append(((*key,not here,h.id),h))
            return min(opts,key=lambda a:a[0])[1]if opts else None
    return Placement
def build(j,a,pred):
    kind,place,billing=a.split('_')
    assert kind in ('cross','spread','slack','surplus','price') and place in ('load','joint')
    x=incremental(policy_class(make_live(j,'hazard',pred),'menu',billing),'lease',billing)
    if place=='load':return meter(x)
    return meter(reserve(x,'grow') if kind=='price' else marginal(x,kind))
