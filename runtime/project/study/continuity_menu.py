"""Preserve a live promotion slot across primary placements and intervene once per broken chain.
Development only. Never reads a future request, departure or precomputed control decision."""
import joint_local as lab
import decision_fork as d
from repair_admission import Extra,model,ROOT
from time import perf_counter_ns
from collections import defaultdict,Counter
from trials import loss
import numpy as np
from profile_cost import mixed

class Seat(Extra):
    pair=False
    early_only=False
    rescue='none'
    balance='bound'
    def attach_group(self):
        super().attach_group()
        self.orphans={}
        self.only_orphans=False
        self.count=Counter()
        self.new_session_plan=None
    def drop_sb(self,s):
        if s.sb is not None and s.sb_len>0 and s.state!='done':
            self.orphans[s.id]=(s.k,self.now)
        return super().drop_sb(s)
    def issue_call(self,s):
        # Clear the record after reset at the engine's actual drop hook.
        reset=s.calls[s.k][3] and s.rec is None and s.ready is None and s.xfer is None
        v=super().issue_call(s)
        if reset:self.orphans.pop(s.id,None)
        return v
    def session_lost(self,s,h):
        if s.sb is not None and s.sb_len>0:self.orphans[s.id]=(s.k,self.now)
        return super().session_lost(s,h)
    def commit(self,s,h,p):
        ok=super().commit(s,h,p)
        if ok:self.orphans.pop(s.id,None)
        return ok
    def available(self,s):
        if self.only_orphans and (s.sb is not None or s.id not in self.orphans):return False
        return super().available(s)
    def domain(self,h):
        return h.gar if self.site=='synthetic' else h.id
    def receiver(self,s,source,candidates,amount):
        # At a single shared source outage, every protected session needs a real slot.
        # Measure occupied domains first, use conditional remaining lifetime as a tiebreak.
        target_domain=self.domain(source);unit=self.W['agent_ctx_cap']+512
        horizon=self.resid_life_samples(s)
        def key(h):
            slots=self.free(h,True)//unit
            rival=sum(self.domain(self.H[self.S[k].host])==target_domain for k in h.sb if self.S[k].host in self.live)
            # A free primary slot may be consumed by a later admission.
            exposed=(self.free(h,False)-amount<unit and not h.prim)
            # Do not count survival to a future time as an observed event.
            return (rival>=slots,exposed,h.ngen,self.match(h,horizon,0.),len(h.prim),len(h.sb),self.queue(h),h.id)
        return min(candidates,key=key,default=None)
    def hosts(self,s,p):
        options=super().hosts(s,p)
        if s.sb is not None or not self.pair:
            yield from options;return
        src=self.H[s.host]
        ok=(h for h in options if self.domain(src)!=self.domain(h))
        dest=self.receiver(s,src,ok,p+512)
        if dest:yield dest
    def initial(self,s,need,exclude):
        if self.balance=='bound':return super().initial(s,need,exclude)
        if self.balance in ('risk','load'):
            self.placement_policy=self.balance
            return super().initial(s,need,exclude)
        # Joint assignment at the first committed input. Account for current deadline,
        # remaining owner risk and loss of usable slot coverage on the chosen primary.
        self.pending_retention=None
        options=[h for h in self.live.values() if h.present and not h.leaving and h.id not in exclude and
                 s.id not in h.sb and self.free(h,True)>=need]
        if not options:return None
        self.places+=1
        low=min(len(h.prim) for h in options)
        life=self.resid_life_samples(s)
        x=s.calls[0][0];slack=self.W['slo']-(self.now-s.t0)
        rows=[]
        for a in options:
            if len(a.prim)>low:continue
            q=self.queue(a)
            pred=q+self.g.t_replay(x)*(1+self.W['beta_pre']*(a.ngen>0))
            at=self.match(a,life,0.)
            cost,kept=self.price_plan(a,need)
            fall=self.backlog(a)+self.W['kappa']*(1.-self.free(a,True)/self.g.cap)
            # A single newly assigned live replica can only reuse a promotion slot
            # that is not already counted for the same source domain.
            collocation=self.domain(a)
            burden=cost
            if self.balance=='pair':
                destinations=[r for r in options if self.domain(r)!=collocation and self.free(r,False)>=x+512]
                r=self.receiver(s,a,destinations,x+512)
                if r is not None:
                    concurrent=sum(self.domain(self.H[self.S[k].host])==collocation for k in r.sb if self.S[k].host in self.live)
                    # Only credit existing feasible first-input offers, without assuming new GPU allowance.
                    b=int((self.now-self.W['t_start'])//30)
                    budget=30*self.W['work_frac']*len(self.live)-self.budget_use.get(b,0.)
                    duration=self.g.t_replay(x)
                    mem=self.P['limit']*len(self.live)*self.g.cap-self.mass
                    if (self.early and pred+min(self.delays)+self.rate<=slack and self.credit>=1 and
                        duration*(1+self.W['beta_pre'])<=budget and x+512<=mem and concurrent<self.free(r,True)//need):
                        window=max(0.,at-self.match(a,[duration+self.queue(r)],0.))
                        burden-=window*(1.-self.match(r,life,0.))
            rows.append(((loss(pred,slack),at+.008*fall+burden),a,kept))
        _,h,kept=min(rows,key=lambda r:r[0])
        if self.scoring():
            self.c['cohost']+=int(bool(h.prim));self.c['admits']+=1
        if self.free(h,False)<need:self.pending_retention=(h.id,need,kept)
        return h
    def optimise(self):
        # Same full/shortest priority and credit accounting as Controlled.
        if not self.pair or self.early_only:super(d.Repair,self).optimise()
        elif self.active and not self.admit_q:self.fill()
        if not self.scoring() or self.admit_q or not self.active or self.rescue=='none':return
        start=perf_counter_ns()
        self.only_orphans=True
        self.first_seen=set()
        try:self.offer_once()
        finally:
            for sid,k,state in self.first_seen:self.orphans.pop(sid,None)
            self.only_orphans=False
            self.micros.append((perf_counter_ns()-start)*1.e-6)
    def fill(self):
        mem,work,credit=self.inputs()
        if mem<=0 or work<=0:return
        used=set()
        for s in sorted((s for s in self.active.values()if self.available(s)and s.ctx>=256 and
                 self.g.t_replay(s.ctx)>=.60*self.W['slo']),key=lambda s:(s.ctx,s.id)):
            new=s.sb is None
            if new and not credit:continue
            p=s.ctx;amount=p-s.sb_len+512*new
            if amount>mem or p<=s.sb_len:continue
            price=self.price(s,p)
            if price>work:continue
            src=self.H[s.host]
            ok=(h for h in super().hosts(s,p) if h.id not in used and self.domain(src)!=self.domain(h))
            h=self.receiver(s,src,ok,p+512) if new else next(ok,None)
            if not h:continue
            assert self.commit(s,h,p)
            used.add(h.id);mem-=amount;work-=price;credit-=new
    def summary(self,*a):
        z=super().summary(*a)
        z['absent']=sum(r['target'] is None for e in z['exits_detail']for r in e['loss'])
        return z
def choose(phase,arm,j):
    if phase!='continuity-seat':
        from handoff_local import select
        return select(phase,arm,j)
    setup,gate=arm.split('_')
    class Model(Seat):
        pair=setup not in ('original','solo')
        early_only=setup=='early'
        placement_policy='solo' if setup=='solo' else 'original'
        balance=setup if setup in ('pair','joint','risk','load') else 'bound'
        rescue=gate
        route_mode='split'
        append_fee=d.append_cost()
        learned=model(j['fold'])
    Model.gate=gate
    return Model
if __name__=='__main__':
    arms=[p+'_'+g for p in ['original','seat','solo','pair'] for g in ['none','short','learned']]+['early_none','joint_none','risk_none','load_none','original_unlearned','seat_unlearned']
    sources=['continuity_menu.py','repair_admission.py','local_menu.py']+[(ROOT/(j['fold']+'.json.gz')).relative_to(d.HERE).as_posix()for j in lab.tasks()]
    lab.study('continuity-seat',arms,"""Development iteration triggered by observed loss of the destination. Reserve capacity at creation by separating co-failing owners and estimating receiver survival. At new admission pair also prices the estimated first usable replica; joint prices existing losses only. Optional intervention is offered only once per broken existing non-empty replica, not after every turn, all original controls and caps. Equal reference inputs and compute. All 17 fit schedules, no new test conditions. Short and unlearned have identical action availability. Evidence is exploratory.""",sources,20)

