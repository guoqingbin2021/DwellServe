"""Joint prefix protection and packet interval from residual service time. Local model. No WAN data."""
from coverage import *
from market import density
import csv
from statistics import median
@lru_cache(None)
def profile():
    with (OUT/'live-acks.csv').open(encoding='utf-8-sig')as f:data=list(csv.DictReader(f))
    return {k:median(float(v['elapsed'])for v in data if int(v['k'])==k)*.001 for k in (1,2,4)}
@lru_cache(50000)
def spacing(deadline_us,step_us,rate_us,speed,hops,delay_us):
    # For a service deadline, choose the smallest billing rate among segment sizes that
    # cover all phases of the send cycle; otherwise retain the largest positive coverage.
    deadline=deadline_us/1e6;step=step_us/1e6;rate=rate_us/1e6
    opts=[]
    for k in (4,2,1):
        dur=hops*8*k*UNIT/1e6/speed+profile()[k]
        # Position i is exported after token i+1. Extra step for the final committed token.
        jitter=dur/step
        if dur>=k*step:continue
        at=max(0.,min(1.,(floor((deadline-delay_us/1e6)/rate)-jitter)/k))
        if at>0:opts.append((-at,profile()[k]/k,k))
    return min(opts)[2]if opts else 0
class Service(Cover):
    interval=0
    blocking=1.
    proactive=False
    wake=False
    gated=True
    def attach_group(self):
        super().attach_group()
        self.segments={}
        self.eligible={}
        self.halt=set()
        self.tickets={}
        self.mem_events=[]
        self.actual_fee=0.
        self.billed_bytes=0
        self.t_after=0.
    def admission_slack(self,s):
        r=self.calls[self.index[s.id,s.k]]
        return self.W['slo']-r[2]-r[4]
    def select_size(self,s):
        if self.interval:return self.interval
        step=self.g.t_dec(self.H[s.host].ngen+1,s.ctx)
        return spacing(round(1e6*self.admission_slack(s)),round(step*1e6),round(self.rate*1e6),self.speed,self.hops,round(max(self.delays)*1e6))
    def set_rate(self,k):
        assert k in (1,2,4)
        self.group=k
        self.packing=profile()[k]
        self.duration=k*UNIT*8/(1e6*self.speed)
    def start_gen(self,s):
        k=self.select_size(s)
        if self.gated and self.admission_slack(s)<self.delays[0]+self.rate:k=0
        self.segments[s.id]=k
        self.set_rate(k or 4)
        if self.scoring():self.c['choice_'+str(k)]+=1
        if not k or not self.blocking:return super().start_gen(s)
        # Constant-rate approximation of packing and target ACK cost: pace even if a planned
        # receiver is unavailable. Calibrated per-position overhead, no future output length.
        old=self.g.t_dec
        self.g.t_dec=lambda b,t:old(b,t)+self.blocking*self.packing/k
        try:return super().start_gen(s)
        finally:self.g.t_dec=old
    def begin_copy(self,s):
        k=self.segments.get(s.id)
        if k and s.state=='gen':
            self.set_rate(k)
            return super().begin_copy(s)
    def schedule(self,sid,log):
        self.set_rate(self.segments[sid])
        return super().schedule(sid,log)
    def on_stream_send(self,sid,log):
        if not self.valid(sid,log):return
        k=self.segments[sid];self.set_rate(k)
        super().on_stream_send(sid,log)
        if log.busy and self.scoring():
            self.actual_fee+=self.packing
            self.billed_bytes+=self.hops*k*UNIT
            self.c['paid_'+str(k)]+=1
    def on_stream_done(self,sid,log):
        if not self.valid(sid,log):return
        self.set_rate(self.segments[sid]);super().on_stream_done(sid,log)
    def candidates(self,s,work,mem,credit):
        if self.engine_arm not in ('bound','density'):
            k=self.segments.get(s.id)
            if not k:return []
            self.set_rate(k)
        return super().candidates(s,work,mem,credit)
    def insure(self,s):
        # Wake only the current call. Do not poll unrelated sessions on every event.
        if not self.wake or s.state!='gen' or not self.scoring()or self.admit_q:return
        if not self.segments.get(s.id) or not self.available(s):return
        mem,work,credit=self.inputs()
        if not mem or not work:return
        self.forecasts.clear();self.dest_cost.clear()
        bids=self.candidates(s,work,mem,credit)
        if bids:
            b=max(bids,key=lambda v:(v.value,-v.work,-v.mem,-v.dest))
            if b.value>0:
                assert self.commit(s,self.H[b.dest],b.end)
                self.c['wake']+=1
    def summary(self,*args):
        r=super().summary(*args)
        assert self.billed_bytes==self.c['stream_bytes']
        r['stream_work_h']=self.actual_fee/3600
        r['total_work_h']=r['H']+r['stream_work_h']
        return r
def evaluate_stream(j,pack,a,klass=Service,truncate=None,perturb=False):
    use,k=a.split(':')
    class Device(klass):
        interval=int(k)
        strict=j.get('strict',True)
        speed=j.get('speed',100.)
        blocking=j.get('blocking',1.)
        wake=use.startswith('wake')
        refresh=not use.startswith('plain')
        recalc=True
    ref=use.replace('wake','base').replace('plain','base')
    sol=runone(j,pack,ref,Device,truncate,perturb)
    if truncate is None:
        sol['arm']=a
        assert sol['network_gb']>0 and sol['stream_work_h']>0
    return sol
def invoke(j,pack,a,measured=True):
    return evaluate_stream(j,pack,a)
protect_run.simulate=invoke
extras=['coverage.py','service.py','results/live-acks.csv','live_stream.py','live_stats.py','runs/live_stream/plan.json']
def sample():
    return [v for i,v in enumerate(dev())if i<24 and i%2==0 or i>=24 and i%2==0]
if __name__=='__main__':
    study('service_checked',sample(),['base.full:4','base.full:2','base.full:0','base.rolling:4','base.rolling:2','base.rolling:0','wake.rolling:0','base.short:0'],
     'Development only. Stream duration from measured synchronous ACK per position. Pace all eligible generation even if no receiver becomes available. All unconfirmed outputs of current generation paid sequentially. Preserve empirical input replay model.',extras)


