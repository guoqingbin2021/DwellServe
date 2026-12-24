"""Reopen placement only on a committed context reset. No future data.
Compare equal guard rules, single placement prices and a joint standby opportunity cost.
"""
import decision_fork as d
import joint_local as lab
from continuity_menu import Seat
from profile_cost import mixed
import numpy as np
from trials import loss

class Handoff(Seat):
    def remap(self,s):
        if self.reset_mode not in ('guarded','priced','stable','protected'):
            return super().remap(s)
        assert s.calls[s.k][3] and s.rec is None and s.ready is None and s.xfer is None
        src=self.H[s.host];need=src.prim[s.id]
        assert need==self.W['agent_ctx_cap']+512
        self.drop_sb(s)
        life=self.resid_life_samples(s)
        x=s.calls[s.k][0]
        def stats(h):
            others=len(h.prim)-int(h==src)
            t=self.queue(h)+(mixed(x) if h.ngen else self.g.t_replay(x))
            return (t>self.W['slo'],others,self.match(h,life,0.),t)
        old=stats(src)
        rows=[]
        for h in self.live.values():
            if h.leaving or not h.present or (h.id!=src.id and self.free(h,False)<need):continue
            miss,n,r,t=z=stats(h)
            if miss>old[0] or n>old[1]:continue
            if self.reset_mode in ('stable','protected') and (r>old[2] or t>old[3]):continue
            def marginal(node,start):
                units=self.options(node)
                return (lab_score(units,start)-lab_score(units,start-1))*1.e-9
            change=0.
            if self.reset_mode in ('priced','protected') and h.id!=src.id:
                change=marginal(h,self.free(h,True)//need)-marginal(src,1+self.free(src,True)//need)
            rows.append(((miss,r+change,n,t,h.id!=src.id,h.id),h,z))
        rank,h,z=min(rows,key=lambda m:m[0])
        assert z[:2]<=old[:2] and z[1]<=old[1]
        if self.scoring():self.c['reset_decisions']+=1
        if h.id==src.id:return
        if self.scoring():
            self.c['reset_moved']+=1
            self.c['reset_improved_risk']+=int(z[2]<old[2])
            self.c['reset_lower_load']+=int(z[1]<old[1])
        before=self.mass,self.primary_tokens,self.evictions
        self.release_primary(src,s.id)
        self.reserve(h,s,need)
        assert before==(self.mass,self.primary_tokens,self.evictions)
        s.host=h.id;s.ctx=0;s.kv=0;s.epoch+=1
    def summary(self,*a):
        r=super().summary(*a)
        for k in ('reset_decisions','reset_moved','reset_improved_risk','reset_lower_load'):
            r[k]=self.c[k]
        return r
from retention_joint import score_full as lab_score
def select(phase,arm,j):
    if phase!='reset-local':
        from stream_frontier import select as other
        return other(phase,arm,j)
    place,style=arm.split('_')
    class Model(Handoff):
        placement_policy='original' if place=='seat' else place
        pair=place=='seat'
        reset_mode=style
        append_fee=d.append_cost()
    return Model
if __name__=='__main__':
    arms=[p+'_'+r for p in ['original','solo','seat'] for r in ['off','safe','guarded','priced','protected']]+['original_load','original_risk','original_stable']
    lab.study('reset-local',arms,"""Development only. No supplemental rebuilds. Allow a change of primary at the real reset, after acceptance of that input only. Same 17 development schedules and budgets. Safe, load and risk reuse the existing renewal controls. Guarded minimizes risk without extra co-tenants or worsening estimated deadline class, priced adds local change of retained slot value, stable and protected also require no greater raw predicted time or risk. All moves must be free of additional eviction or additional reservations. Evaluate all outcomes, no final test.""",['handoff_local.py','continuity_menu.py','repair_admission.py','local_menu.py'],20)

