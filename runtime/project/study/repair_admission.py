"""One extra non-overlapping stale rebuild per tick, with a no-op alternative.
Uses only the tree excluding this date / fault seed. No reference trajectory lookup.
"""
import decision_fork as d
from joint_local import study
from retention_joint import Joint
from collections import Counter
from time import perf_counter_ns
from commit_state import UNIT
import numpy as np
from pathlib import Path
from functools import lru_cache
ROOT=d.DIR/'learning'/'transfer'
def predict(obj,f):
    x=[f[k]for k in obj['cols']]
    z=obj['start']
    for nodes in obj['trees']:
        i=0
        while True:
            k,t,l,r,v=nodes[i]
            if not l and not r:break
            i=l if x[k]<=t else r
        z+=v
    return 1./(1.+__import__('math').exp(-(obj['intercept']+z*obj['slope'])))
@lru_cache(24)
def model(fold):
    z=d.readz(ROOT/(fold+'.json.gz'))
    assert z['exclude']==[fold] and z['slope']>=0
    return z

class Extra(Joint):
    route_mode='split'
    gate='learned'
    potential=d.Reserve.potential
    obligations=d.Reserve.obligations
    def attach_group(self):
        super().attach_group()
        self.first_seen=set();self.extra=Counter()
        self.inflight={}
    def optimise(self):
        # The base schedule first, without Repair's residual loop.
        super(d.Repair,self).optimise()
        if not self.scoring() or self.admit_q or not self.active:return
        begin=perf_counter_ns()
        try:self.offer_once()
        finally:self.micros.append((perf_counter_ns()-begin)*1.e-6)
    def offer_once(self):
        mem,work,credit=self.inputs()
        if not mem or not work:return
        self.inflight={sid:j for sid,j in self.inflight.items() if self.matches(j)}
        locked=set(h for j in self.inflight.values() for h in (j.dest.source,j.dest.receiver))
        menu=[];mu=None
        for s in self.active.values():
            key=(s.id,s.k,s.state)
            if key in self.first_seen or not self.available(s) or s.kv<s.ctx or s.ctx<256 or self.g.t_replay(s.ctx)<.6*self.W['slo']:continue
            if s.state=='think' and s.ctx>=9000:continue
            fresh=s.sb is None;amount=s.ctx-s.sb_len+512*int(fresh)
            if amount>mem or (fresh and not credit):continue
            m=sum(max(0,b-max(s.sb_len,a))for a,b in self.spans.get(s.id,()))
            if m*self.rate<=self.threshold:continue
            path,fee,eta,wire=self.repair_route(s)
            if fee>work:continue
            src=self.H[s.host]
            hh=self.live.values() if fresh else [self.H[s.sb]]
            ok=(h for h in hh if h.present and not h.leaving and h.id!=s.host and self.free(h,True)>=self.bud(s,s.ctx+512)
                   and self.free(h,False)>=amount and (self.site!='synthetic' or src.gar!=h.gar))
            h=min(ok,key=lambda h:(h.ngen,len(h.prim),len(h.sb),self.queue(h),self.risk(h,[30.]),h.id),default=None)
            if h is None:continue
            self.first_seen.add(key);self.extra['choices']+=1
            if s.host in locked or h.id in locked:
                self.extra['restricted']+=1;continue
            f=d.observe(self,s,h,mem,work,credit,fee,eta,wire,m,amount)
            remain=work-f['live_reserve_s']
            if fee>remain:
                self.extra['restricted']+=1;continue
            # The empirical branch labels include early death of both endpoints.
            # Conditional incremental exposure is a pricing proxy, not a causal probability.
            if mu is None:
                mu=sum(self.match(v,[30.,60.,300.],0.) for v in self.live.values())/len(self.live)
            p=predict(self.learned,f) if self.gate!='unlearned' else 1.
            dep=self.match(src,[eta],0.);leave=self.match(h,[eta],0.)
            future=[t for t in [30.,60.,300.] if t>eta]
            a=max(0.,self.match(src,future,0.)-dep)/max(1e-12,1-dep) if future else 0.
            b=max(0.,1.-self.match(h,future,0.))/max(1e-12,1.-leave) if future else 0.
            share=max(amount/mem,fee/remain,wire*UNIT*8./(1.e6*self.speed*30.))
            price=0. if self.gate=='free' else mu*share
            value=p*a*b-price
            if self.gate=='short':rank=(-s.ctx,-s.id)
            else:
                if value<=0:
                    self.extra['blocked']+=1;continue
                rank=(value,-eta,-s.id)
            menu.append((rank,s,h,path,fee,wire))
        if not menu:return
        self.extra['ambiguous']+=int(len(menu)>1)
        rank,s,h,path,fee,wire=max(menu,key=lambda r:r[0])
        self.offer=(s.id,fee,path)
        try:assert self.commit(s,h,s.ctx)
        finally:self.offer=None
        self.inflight[s.id]=self.op[s.id]
        self.c['repair_issued']+=1;self.extra['admitted']+=1
        self.c['repair_credit_s']+=fee;self.c['repair_planned_kv']+=wire
    def summary(self,*a):
        z=super().summary(*a)
        for key in ('choices','admitted','blocked','restricted','ambiguous'):z[key]=self.extra[key]
        z['planner_p99']=float(np.quantile(self.micros,.99)) if self.micros else 0.
        assert z['admitted']==z['repair_issued']<=z['choices']
        assert z['repair_finished']<=z['repair_issued'] and z['repair_sent']<=z['repair_planned_kv']
        return z
def policy(arm,j):
    place,flag=arm.split('_')
    class Model(Extra):
        append_fee=d.append_cost()
        placement_policy=place
        gate=flag
        learned=model(j['fold'])
    return Model
if __name__=='__main__':
    from joint_local import tasks
    note="""Same 17 development schedules. Fixed 1 s, 20%, 12% and 100 Mbps. Protection controller can accept at most one previously unsupported costly build per tick. All arms preserve live upper-bound credits and reject overlapping endpoints. Short selects shortest eligible session. Free omits the dominant-share price, unlearned sets completion probability to one. Learned uses grouped training predictions. Compare original, direct placement and joint. No interventions from future traces. Costs and calibration are surrogates. Report even unfavorable cases."""
    files=['repair_admission.py','opportunity_fit.py','local_menu.py']+[(ROOT/(j['fold']+'.json.gz')).relative_to(d.HERE).as_posix()for j in tasks()]
    study('repair-admission',[p+'_'+g for p in ('original','joint','solo') for g in ('learned','unlearned','free','short')],note,files,18)

