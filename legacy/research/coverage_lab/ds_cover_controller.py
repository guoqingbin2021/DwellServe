"""Local reserve experiment. Only entered by original simulator hooks, no future trace or exit times."""
from collections import Counter
import math
def build(base,hold,bridge):
    class Pool(base):
        def attach_group(self):
            super().attach_group()
            self.measure=Counter()
            self.deferred_since={}
        def try_admit(self,s):
            # Only fresh sessions pass here. Recoveries have their original priority.
            if hold and self.now-s.t0>self.W['slo'] and len(self.live)>1 and self.active:
                n=0
                for h in self.live.values():
                    if not h.leaving and h.present:n+=self.free(h,True)//12512
                    if n>=2:break
                if n==1:
                    self.deferred_since.setdefault(s.id,self.now)
                    self.measure['deferrals']+=1
                    return False
            ok=super().try_admit(s)
            if ok and s.id in self.deferred_since:
                self.measure['deferred_jobs']+=1
                self.measure['first_deferral_to_start_s']+=self.now-self.deferred_since.pop(s.id)
            return ok
        def enqueue(self,h,j):
            val=super().enqueue(h,j)
            if not bridge or j.kind!='call' or not self.admit_q:return val
            # Keep FIFO intact, never delay an urgent recovery in the queue.
            if any(k=='rec' for k,_ in self.admit_q):return val
            s=self.S[j.sid]
            if s.sb_busy or s.rec is not None or s.host!=h.id or h.leaving or s.state!='queued':return val
            assert j.p0==s.ctx and j.n==s.calls[s.k][0]
            start=s.ctx;end=start+j.n
            assert end<=self.W['agent_ctx_cap']==12000
            new=s.sb is None;amt=end-s.sb_len+512*int(new)
            # Check receiver availability before calling the budget ledger.
            if not any(r.id!=h.id and r.present and not r.leaving and self.free(r,True)>=12512 for r in self.live.values()):return val
            mem,work,credit=self.inputs()
            new=s.sb is None;amt=end-s.sb_len+512*int(new)
            if (new and not credit) or amt>mem or amt<=0 or self.price(s,end)>work:return val
            try:
                s.ctx=end
                opts=[r for r in self.hosts(s,end) if self.site!='synthetic'or r.gar!=h.gar]
                dest=min(opts,key=lambda r:self.rank_receiver(r,s,h,amt),default=None)
                if dest is not None and self.commit(s,dest,end):
                    self.measure['queued_commits']+=1
                    self.measure['queued_new']+=int(new)
            finally:s.ctx=start
            return val
        def summary(self,*args):
            z=super().summary(*args)
            assert not self.deferred_since
            z['policy']=dict(self.measure)
            return z
    return Pool

