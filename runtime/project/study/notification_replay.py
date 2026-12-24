"""Observed alert timing stress. Physical removal is immediate; recovery dispatch sees delayed notifications."""
from adaptive_window import *
from window_recovery import Recovery,Window
from statistics import median
import policy_run,admission,protect_run
from unittest.mock import patch
COSTS=HERE/'results'/'failover-costs.json'
SCENARIOS=['channel','common','independent']
ROUTES=['adaptive_matched_bound','matched_bound','wait_matched_bound','adaptive_edge_greedy','adaptive_augment']
class Timed(Window):
    observe_time=Adaptive.observe_time
    def attach_group(self):
        super().attach_group()
        self.delay=0.
        self.origin=None;self.latest=None;self.past=deque(maxlen=32)
        self.after_loss={}
        self.trailer={}
        self.touched=set()
        self.pending_notices=set()
        self.notices=[]
    def on_hdep(self,hid,arg):
        self.losses=[]
        super().on_hdep(hid,arg)
        assert hid not in self.pending_notices
        self.pending_notices.add(hid)
        self.push(self.now+self.lags[hid],'identified',hid,self.losses)
        self.losses=None
    def session_lost(self,s,h):
        assert h.gone and s.host==h.id and s.id not in self.deferred
        state=s.state
        if state=='gen':
            frac=min(1.,(self.now-s.gen_start)/max(1.e-9,s.gen_end-s.gen_start))
            n=int(frac*s.gen_o)
            assert 0<=n<=s.gen_o
            s.ctx+=n
            s.o_rem=s.gen_o-n
            s.state='intr';s.stall_t=self.now
            # Measured service covers up to the last eight committed decode positions only.
            self.trailer[s.id]=min(8,n)
        elif state!='intr':self.trailer[s.id]=0
        self.touched.discard(s.id)
        self.deferred[s.id]=self.now,state,s.k,s.ctx
        self.losses.append((s,h))
    def on_identified(self,hid,lost):
        self.pending_notices.remove(hid)
        if self.scheme=='adaptive':self.observe_time()
        else:self.delay=.005 if self.scheme=='fixed' else 0.
        self.notices.append((self.now,hid,len(lost)))
        if not lost:return
        if not self.pending:
            assert self.deadline is None
            self.deadline=self.now+self.delay
            self.push(self.deadline,'window_close',None)
        for s,h in lost:
            assert h.id==hid and s.host==hid and s.id in self.deferred
            self.after_loss[s.id]=self.now
        self.pending.extend(lost)
    def on_window_close(self,a,b):
        assert self.now==self.deadline and self.pending
        self.deadline=None
        batch=list(self.pending)
        for s,h in batch:
            t,state,k,c=self.deferred[s.id]
            assert h.gone and s.host==h.id and s.k==k and s.ctx<=c
            assert t<=self.after_loss[s.id]<=self.now and self.now-self.after_loss[s.id]<=.01000001
            if state=='gen':assert s.state=='intr'and s.stall_t==t
        if len(batch)>1:self.flush()
        else:
            s,h=self.pending.pop()
            super(Recovery,self).session_lost(s,h)
        self.c['dispatch_batches']+=1
        self.c['multi_origin']+=int(len({h.id for s,h in batch})>1)
        for s,h in batch:
            t,state,k,ctx=self.deferred.pop(s.id)
            at=self.after_loss.pop(s.id)
            if not self.scoring():
                assert not self.W['m0']<=t<self.W['m1']
                continue
            e,=[r for r in self.exits[h.id]['loss'] if r['sid']==s.id]
            assert self.exits[h.id]['t']==t and e['t']==self.now and e['k']==k
            e.update(fault_t=t,notice_t=at,hold=self.now-t,at_loss=state)
            self.c['lag_us']+=round((at-t)*1e6)
            self.c['hold_us']+=round((self.now-at)*1e6)
            self.c['waited']+=int(self.now>at)
    def snapshot(self,s):
        ctx,left,extra=super().snapshot(s)
        if s.state=='intr':left-=self.trailer.get(s.id,0)*self.rate
        return ctx,left,extra
    def kick(self,h):
        # Replace (do not add to) the cost of up to eight trailing decode tokens in a recovery job.
        if h.run is not None or h.gone or not h.q or self.rate<=0:return super().kick(h)
        assert self.P['disc']=='edf'
        j=min(h.q,key=lambda x:(x.kind=='sb',x.dl,x.seq))
        if j.kind not in ('rec','delta'):return super().kick(h)
        s=self.S[j.sid]
        if s.state!='intr' or not self.trailer.get(s.id):return super().kick(h)
        start=j.p0+j.done
        n=min(self.g.chunk,j.n-j.done)
        assert s.ctx==j.p0+j.n
        overlap=max(0,start+n-max(start,s.ctx-self.trailer[s.id]))
        if not overlap:return super().kick(h)
        old=self.g.t_pre
        def measured(count,offset):
            assert count==n and offset==start
            return (old(n-overlap,start)if n!=overlap else 0.)+self.rate*overlap
        self.g.t_pre=measured
        try:out=super().kick(h)
        finally:self.g.t_pre=old
        assert h.run is j
        self.touched.add(s.id)
        self.c['trailing_positions_started']+=overlap
        return out
    def resume_gen(self,s):
        # A paid replay of the final committed position already yields the next token.
        if s.id in self.touched:
            self.touched.remove(s.id)
            if s.o_rem>0:
                s.o_rem-=1;s.ctx+=1;s.kv+=1
                self.c['first_in_replay']+=1
        self.trailer.pop(s.id,None)
        return super().resume_gen(s)
    def summary(self,*args):
        assert not self.after_loss and not self.deferred and not self.pending_notices
        r=super().summary(*args)
        r['alert_digest']=fingerprint(self.notices)
        r['timing_digest']=fingerprint([(t,h)for t,h,k in self.notices])
        return r
@lru_cache(None)
def costs():return json.loads(COSTS.read_bytes())
def lag_draws(j,scenario,hosts,cost):
    draws=cost['channel' if scenario=='channel' else 'process']
    out={}
    for i,(domain,t,e,_,_)in enumerate(hosts):
        # Exact same lag for the four members of an underlying cut in the common case.
        key=(domain,i%4) if scenario=='common' else (i,)
        out[i]=random.Random(str((745,j['seed'],*key))).choice(draws)
    return out
def one(j,pack,a,cost,truncate=None,perturb=False):
    scenario,arm=a.split('/',1)
    lag=lag_draws(j,scenario,pack[3],cost)
    name=arm.removeprefix('adaptive_').removeprefix('wait_')
    class Model(Timed):
        scheme='adaptive' if arm.startswith('adaptive_')else 'fixed'if arm.startswith('wait_')else 'instant'
        lags=lag
        rate=cost['sequential8']/8
    with patch.object(policy_run,'Recovery',Model),patch.object(admission,'assignment',SOLVE[name]):
        result=evaluate(j,pack,'matched_bound',0.,truncate,perturb)
    if truncate is None:result['arm']=a
    return result
def run_one(j,pack,a,measured=True,truncate=None,perturb=False):
    assert measured
    return one(j,pack,a,costs(),truncate,perturb)
protect_run.simulate=run_one
protect_run.prepare=build
if __name__=='__main__':
    protect_run.run('notification',fresh(),[s+'/'+a for s in SCENARIOS for a in ROUTES],'calibrated',
        """Sensitivity only. Reuse all 160 randomized skew schedules. Empirical delay from 60 closures and 12 process exits plus mean paired dispatch and return overhead. Timing drawn with replacement independently by host, or common per cut for the process case. Delayed recovery notification, not stale placement: physical exits immediately remove capacity. Substitute measured per-token service for up to eight newly produced positions in interrupted decodes, linearly scaled, original interference modifier and prefill model otherwise. Reserve nominal trailing service in first-slot feasibility estimate. No claim of live accuracy. Per scenario, eight simultaneous differences D/A per ten thousand vs immediate, fixed 5ms, adaptive edge greedy, adaptive augment, stratified 30000 paired draws. No refitting.""",
        ['notification_replay.py','adaptive_window.py','window_recovery.py','recovery_holdout.py','recovery_skew.py',
         'check_recovery.py','failover_device.py','failover_stats.py','results/failover-costs.json','runs/adaptive_fresh/plan.json','runs/failover_device/plan.json']+
         ['runs/failover_device/'+f.name for f in (HERE/'runs/failover_device').glob('0??.json')])

