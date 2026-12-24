"""Stage 1. Controlled comparison of placement and standby depth. No lookahead."""
from workload import AgentCapacity,Impulse,require
import math
from functools import lru_cache

class Controlled(Impulse):
    def __init__(self,*a):
        super().__init__(*a)
        self.cut=lru_cache(maxsize=20000)(self.length)

    def length(self,old,end,projected,available_us):
        # Current committed prefix is the upper bound. Test in order, because
        # the measured chunk surface need not be monotone at a chunk boundary.
        for p in range(old,end,256):
            if (1+self.W['beta_pre'])*self.g.t_replay(projected-p,p)<=available_us/1e6:
                return p
        # If the in-progress tail alone is too large, a full copy is an
        # upper bound for subsequent turns, with no claim of saving this call.
        return end

    def depth(self,s,h):
        if self.style=="full":return s.ctx
        slack=self.W["slo"]
        ctx=s.ctx
        if s.state=="gen":
            row=self.calls[self.index[s.id,s.k]]
            slack-=row[2]+row[4]
            ctx+=int(max(0.,self.now-s.gen_start)/self.g.t_dec(1,s.ctx))
        ctx=min(ctx,self.W["agent_ctx_cap"])
        # Detection and handoff are instantaneous in this simulator.
        slack-=self.backlog(h)+self.g.t_dec(h.ngen+1,ctx)
        if h.run is not None and h.run.kind=="sb":slack-=max(0.,h.busy_until-self.now)
        return self.cut(s.sb_len,s.ctx,ctx,math.floor(slack*1e6))

    def optimise(self):
        if not self.active or not self.P['limit'] or self.admit_q:return
        mem,work,credit=self.inputs()
        if self.scoring():
            self.c['active_ticks']+=1
            self.c['near_cap']+=int(mem<.05*self.P['limit']*self.g.cap*len(self.live))
        if mem<=0 or work<=0:return
        options=sorted((s for s in self.active.values()if self.available(s) and s.ctx>=256 and
            self.g.t_replay(s.ctx)>=.60*self.W['slo']),key=lambda s:(s.ctx,s.id))
        if not options:return
        ranks={}
        used=set()
        def order(h):
            if h.id not in ranks:
                ranks[h.id]=(self.backlog(h)+.10*h.ngen+.05*len(h.q)+.15*(1-self.free(h,False)/self.g.cap)+self.risk(h,[300]),h.id)
            return ranks[h.id]
        eligible=sorted((h for h in self.live.values()if h.present and not h.leaving and
                         self.free(h,True)>=self.W["agent_ctx_cap"]+512),key=order)
        for s in options:
            new=s.sb is None
            if new and not credit:continue
            candidates=eligible if new else [self.H[s.sb]]
            for h in candidates:
                if h.id in used or h.id==s.host or h.leaving or not h.present or self.free(h,True)<self.bud(s,s.ctx+512):continue
                if self.site=="synthetic" and self.H[s.host].gar==h.gar:continue
                p=self.depth(s,h)
                if p<=s.sb_len:break
                amount=p-s.sb_len+512*int(new)
                if amount>mem:
                    if self.scoring():self.c["mem_reject"]+=1
                    break
                if self.free(h,False)<amount:continue
                price=self.price(s,p)
                if price>work:
                    if self.scoring():self.c["work_reject"]+=1
                    break
                require(self.commit(s,h,p),"dispatch")
                used.add(h.id)
                mem-=amount
                work-=price
                credit-=new
                break

def factory(E,arm,job,w):
    location,depth=arm.split("_")
    require(location in ("risk","load") and depth in ("full","need"),"arm")
    class Fixed(Controlled,AgentCapacity,E.Sim):
        style=depth
    pol=E.P(arm,"least","eager","eager","edf","none",True)
    pol.update(trim=True,on_tick=lambda sim:sim.optimise())
    return Fixed,pol,("match" if location=="risk" else "least")

