"""Reopen a placement decision when a committed input explicitly retires its old context.
Fixed slots, no displacement of other reservations. Old home remains a feasible control.
"""
from rotation import *
class Renewal(Rotate):
    reset_mode='off'
    def attach_group(self):
        self.renew_times=[]
        super().attach_group()
    def remap(self,s):
        src=self.H[s.host]
        assert src.present and not src.leaving and s.id in src.prim
        x=s.calls[s.k][0]
        life=self.resid_life_samples(s)
        need=src.prim[s.id]
        assert need==self.W['agent_ctx_cap']+512
        choices=[]
        self.drop_sb(s)
        for h in self.live.values():
            if h.leaving or not h.present or (h.id!=src.id and self.free(h,False)<need):continue
            others=len(h.prim)-int(h.id==src.id)
            time=self.queue(h)+(mixed(x) if h.ngen else self.g.t_replay(x))
            miss=time>self.W['slo']
            risk=self.match(h,life,0.)
            if self.reset_mode=='risk':rank=miss,risk,others,time
            elif self.reset_mode=='load':rank=miss,others,time,risk
            elif self.reset_mode=='rescue':rank=miss,h.id!=src.id,others,risk,time
            elif self.reset_mode=='safe':rank=miss,others,risk,time
            else:raise ValueError(self.renew)
            item=rank,h.id!=src.id,h.id,h,risk,time,others
            if h.id==src.id:stay=item
            choices.append(item)
        best=min(choices)
        if self.scoring():
            self.c['reset_decisions']+=1
            self.c['reset_previous_miss']+=int(stay[5]>self.W['slo'])
            self.c['reset_avoidable']+=int(stay[5]>self.W['slo']>=best[5])
        h=best[3]
        if h.id==src.id:return
        assert self.free(h,False)>=need and best[0][0]<=stay[0][0]
        if self.scoring():
            self.c['reset_moved']+=1
            self.c['reset_improved_risk']+=int(best[4]<stay[4])
            self.c['reset_lower_load']+=int(best[6]<stay[6])
        before=(self.mass,self.primary_tokens,self.evictions)
        self.release_primary(src,s.id)
        self.reserve(h,s,need)
        assert (self.mass,self.primary_tokens,self.evictions)==before
        s.host=h.id;s.ctx=s.kv=0;s.epoch+=1
    def on_call(self,sid,ep):
        s=self.S[sid]
        if (s.state=='think' and s.host in self.live and not self.H[s.host].leaving and not s.hit and
            not s.pend and s.ready is None and s.xfer is None and s.rec is None and s.calls[s.k][3] and self.reset_mode!='off'):
            t=perf_counter_ns()
            self.remap(s)
            if self.scoring():self.renew_times.append((perf_counter_ns()-t)*1.e-6)
        super().on_call(sid,ep)
    def summary(self,*args):
        r=super().summary(*args)
        r['reset_p99']=float(np.quantile(self.renew_times,.99))if self.renew_times else 0.
        return r
def evaluate_renew(j,pack,a,measured=True,cls=Renewal,truncate=None,perturb=False):
    mode,name=a.split('|')
    class Model(cls):reset_mode=mode
    r=run_rotate(j,pack,name,measured,Model,truncate,perturb)
    if truncate is None:r['arm']=a
    return r
protect_run.simulate=evaluate_renew
d4=d3+['renewal.py']
if __name__=='__main__':
    study('renewal_fit',sample(),['safe|-/base.rolling:0','safe|e/base.rolling:0','rescue|-/base.rolling:0',
            'load|-/base.rolling:0','risk|-/base.rolling:0','safe|-/base.full:2','safe|-/base.short:0'],
           'Development only. Reuse exactly the same 24 days/seeds as online_check. Primary, input and token budgets unchanged. Compare free reset, queue-only, risk-only and rescue-only. No future request values or departures.',d4)

