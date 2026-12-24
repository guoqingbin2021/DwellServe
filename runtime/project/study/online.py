"""Release known prompt at admission. Strict interrupted replay, micro-step preemption, no history peeking."""
from service import *
from statistics import mean
from time import perf_counter_ns
class Online(Service):
    early=False
    rule='fixed'
    aware=False
    def attach_group(self):
        super().attach_group()
        self.unsynced={}
        self.torn={}
        self.guard_time=[]
    def initial(self,s,need,exclude):
        if not self.aware:return super().initial(s,need,exclude)
        rows=[]
        self.places+=1
        life=self.resid_life_samples(s)
        x=s.calls[0][0];slack=self.W['slo']-(self.now-s.t0)
        for h in self.live.values():
            if h.id in exclude or h.leaving or not h.present or s.id in h.sb or self.free(h,True)<need:continue
            predicted=self.queue(h)+(mixed(x)if h.ngen else self.g.t_replay(x))
            risk=self.match(h,life,0.)
            # Price the currently active replica at risk of eviction on this destination.
            room=self.free(h,False)
            displacement=0.
            for sid in sorted(h.sb,key=h.sb.get):
                if room>=need:break
                room+=h.sb[sid]
                old=self.S[sid]
                if old.state=='gen' and old.host in self.live:
                    exposure=self.match(self.H[old.host],life,0.)
                    displacement+=exposure
            rows.append(((predicted>slack,len(h.prim),risk+displacement,predicted,h.id),h))
        return min(rows,key=lambda r:r[0])[1]if rows else None
    def session_lost(self,s,h):
        # No KV allocated from this job past a prompt that has not completed at the primary
        # will be reused in a queued failure. Include repeated interruptions in the replay bill.
        prior=self.frozen.get(s.id) if s.state=='intr' else None
        super().session_lost(s,h)
        if prior is not None:
            p,n,k,d=prior
            self.frozen[s.id]=(p,n,0,-1)
        if self.scoring() and s.id in self.frozen:
            p,n,k,dest=self.frozen[s.id]
            self.torn[s.id]=(n,k,self.now)
    def on_identified(self,hid,lost):
        for s,h in lost:
            if s.state=='queued'and s.sb_len>s.ctx:
                s.sb_len=s.ctx
                self.c['discard_speculative']+=1
        super().on_identified(hid,lost)
    def kick(self,h):
        # All arms permit preemption between decode positions. Serve foreground calls
        # ahead of a replay that has already missed its SLO, using the visible log only.
        if h.run is not None or h.gone or not h.q:return super().kick(h)
        undo=[]
        for job in h.q:
            if job.kind not in ('rec','delta')or job.sid not in self.frozen:continue
            s=self.S[job.sid]
            if s.state=='intr':
                r=self.calls[self.index[s.id,s.k]]
                dl=s.stall_t+self.W['slo']-r[2]-r[4]
                if dl<self.now:
                    undo.append((job,job.dl));job.dl=self.now+self.W['slo']*2
        j=min(h.q,key=lambda x:(x.kind=='sb',x.dl,x.seq))
        old=self.g.chunk
        if j.kind in ('rec','delta')and j.sid in self.frozen and self.S[j.sid].host==h.id:
            s=self.S[j.sid];p,n,k=self.ready_log(s)
            start=j.p0+j.done
            if start<p:
                self.g.chunk=min(old,p-start)
            else:
                self.g.chunk=max(1,p+k+1-start)
                self.c['decode_quanta']+=1
        try:return super().kick(h)
        finally:
            self.g.chunk=old
            for job,dl in undo:job.dl=dl
    def enqueue(self,h,j):
        super().enqueue(h,j)
        if j.kind!='call'or not self.early or self.admit_q:return
        s=self.S[j.sid]
        if s.sb_busy or s.rec is not None or s.host!=h.id or h.leaving or s.state!='queued':return
        assert j.p0==s.ctx and j.n==s.calls[s.k][0]
        prev=s.ctx;end=prev+j.n
        assert end<=self.W['agent_ctx_cap']
        q=self.now-s.call_t+(mixed(j.n,prev)if h.ngen else self.g.t_replay(j.n,prev))
        if q+min(self.delays)+self.rate>self.W['slo']:return
        mem,work,credit=self.inputs()
        new=s.sb is None
        cost=self.price(s,end)
        if new and not credit or end-s.sb_len+512*new>mem or cost>work:return
        # The coordinator has accepted all input IDs before the primary prefill. s.ctx is
        # temporarily the dispatch validation bound only. The engine advances it at normal completion.
        t=perf_counter_ns()
        try:
            s.ctx=end
            places=[]
            for r in self.hosts(s,end):
                if self.site=='synthetic'and h.gar==r.gar:continue
                risk=self.risk(r,[30.])
                places.append(((r.ngen,len(r.prim),len(r.sb),self.queue(r),risk,r.id),r))
            if not places:return
            r=min(places,key=lambda z:z[0])[1]
            if self.commit(s,r,end):
                self.c['early_issued']+=1
                self.c['early_new']+=int(new)
        finally:
            s.ctx=prev
            if self.scoring():self.guard_time.append((perf_counter_ns()-t)*1.e-6)
    def select_size(self,s):
        if self.rule!='phase':return super().select_size(s)
        # Use the observed destination-specific bandwidth and upper quantile of the
        # measured detection/dispatch delay. Require 1 extra replay step for uncertainty.
        step=self.g.t_dec(self.H[s.host].ngen+1,s.ctx)
        return spacing(round(1e6*(self.admission_slack(s)-self.rate)),round(step*1e6),
                       round(self.rate*1e6),self.speed,self.hops,round(max(self.delays)*1e6))
    def summary(self,*a):
        r=super().summary(*a)
        r['early_p99']=np.quantile(self.guard_time,.99)if self.guard_time else 0.
        return r
def simulate(j,pack,a,measured=True,cls=Online,truncate=None,perturb=False):
    flags,label=a.split('/')
    class Model(cls):
        early='e'in flags
        aware='a'in flags
        rule='phase'if 'p'in flags else 'fixed'
    result=evaluate_stream(j,pack,label,Model,truncate,perturb)
    if truncate is None:result['arm']=a
    return result
protect_run.simulate=simulate
d2=extras+['online.py']
if __name__=='__main__':
    study('online_check',sample(),['-/base.full:2','-/base.rolling:0','e/base.rolling:0','ep/base.rolling:0','a/base.rolling:0','ea/base.rolling:0','e/base.full:0','-/base.short:0'],
        'Development. Same debit, preemptible strict replay for every arm. e: dispatch on committed prompt; a: placement pricing evictions; p: one extra step safety buffer.',d2)

