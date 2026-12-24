"""Couple primary admission to standby promotion room through a conditional resource constraint."""
from fcontrol import *
from fcontrol import DEPS as DF
DEPS=DF+['fcontrol.py']
def reserve(cls,style):
    class Protected(cls):
        def choose_live(self,s,exclude,stay):
            x=s.calls[s.k][0];claim=x+TURN+EXTRA
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0.)
            opts=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=2 or any(i in self.growth for i in h.prim)):continue
                if not elastic.fits(h,s.id,claim):continue
                lag=self.queue(h)+(concurrent(x) if h.ngen else self.g.t_replay(x))
                if s.id==self.overtaking and lag>dt:continue
                room=26000-sum(h.prim.values())+h.prim.get(s.id,0)
                damage=0.;next_risk=set()
                if n:
                    for i in h.sb:
                        a=self.S[i]
                        if a.host not in self.live or i not in self.since or a.state!='gen':continue
                        req=self.since[i]+TURN+EXTRA
                        if req>room:continue
                        # Binding now or upon a single additional context extension.
                        if req+claim<=room and (style!='grow' or req+claim+TURN<=room):continue
                        if a.host in next_risk:continue
                        if self.admission_slack(a)<=max(self.delays):continue
                        damage+=self.p(self.H[a.host]);next_risk.add(a.host)
                opts.append(((lag>dt,n,self.p(h)+damage,lag,not here,h.id),h))
            return min(opts,key=lambda t:t[0])[1] if opts else None
    return Protected
def controller(j,a,pred,kindcheck='marg'):
    kind,place,billing=a.split('_')
    assert kind in ('shift','grow','renew') and place in ('joint','load')and billing in ('gross','marg')
    menu=policy_class(make_live(j,'hazard',pred),'menu',billing)
    solid=policy_class(make_live(j,'hazard',pred),'solid',billing)
    class Pressure(menu):
        def optimise(self):
            total=26000*len(self.live)*self.P['limit']
            active=sum(1 for s in self.active.values()if s.state=='gen')
            # Midpoint between the 3000-position turn and 12000-position capacity.
            self.scarce=(active*((TURN+12000)//2+EXTRA)>total)
            super().optimise()
        def value(self,s,rho):
            if s.sb is not None and s.state=='gen' and s.id in self.since:
                h=self.H[s.sb]
                if not physical(h,s.id,self.since[s.id]+TURN+EXTRA) and not s.sb_busy:
                    if self.admission_slack(s)>max(self.delays):
                        self.seal['unusable']+=1
                        self.drop_sb(s)
            if kind=='renew' and s.sb_len and not s.sb_busy and s.state=='gen' and s.id in self.steps:
                # Retain and renew a paid head rather than re-rank it like a cold entry.
                rho=max(rho,1.)
            if self.scarce:return super().value(s,rho)
            return solid.value(self,s,rho)
    return reserve(Pressure,'grow'if kind=='grow'else'current')if place=='joint'else Pressure
def build(j,a,pred):return meter(controller(j,a,pred))
