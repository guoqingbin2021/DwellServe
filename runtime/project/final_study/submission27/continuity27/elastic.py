"""Turn-bounded growth. A resident may expand to the full cap only if a completion order still exists."""
from collections import Counter
from time import perf_counter_ns

FULL=12512
EXTRA=512
TURN=3000
CAP=26000

def safe(holds,limit=CAP):
    return (not holds or (max(holds)<=FULL and min(holds)>=EXTRA and sum(holds)-max(holds)<=limit-FULL))

def fits(h,sid,request):
    return safe([x for i,x in h.prim.items()if i!=sid]+[request])

def elastic(parent,guard):
    width,admit=3,2
    class Elastic(parent):
        def attach_group(self):
            super().attach_group()
            assert self.g.cap==CAP and self.W['agent_ctx_cap']==12000
            self.growth={}
            self.issuing=None
            self.incoming={}
            self.stat=Counter()
            self.delay_alloc=[]
            self.max_active=0
            self.max_gen=0
            self.in_retry=False
            self.debt=False
            self.bypass_count=0
            self.guard_since=None
            self.overtaking=None
        def free(self,h,evict_ok):
            value=super().free(h,evict_ok)
            if evict_ok and len(h.prim)>=width and getattr(self,'issuing',None) not in h.prim:
                return min(value,FULL-1)
            return value
        def bud(self,s,tok):
            if getattr(self,'issuing',None)==s.id:
                return self.incoming[s.id]
            return super().bud(s,tok)
        def reserve(self,h,s,tok):
            if s.id in self.incoming:
                tok=self.incoming[s.id]
            elif (getattr(self,'rightsize',False) and s.state=='intr' and self.routing and self.claim==h.id
                    and s.sb is None and s.kv>0 and s.id in self.since):
                target=self.since[s.id]+TURN+EXTRA
                assert target<=FULL and s.ctx+EXTRA<=target
                if fits(h,s.id,target):tok=target
                assert target<=tok<=FULL
                if tok<FULL and self.scoring():self.stat['smaller']+=1
            elif s.state=='think' and s.host==h.id and s.id in h.prim and s.rec is None:
                tok=s.ctx+EXTRA
            else:
                # The original cold path may request ctx+1024. Its second 512 is conservative.
                # Actual context plus recovery workspace never exceeds FULL.
                tok=FULL
            assert fits(h,s.id,tok),(s.id,tok,s.state,h.prim,self.now)
            super().reserve(h,s,tok)
            self.max_active=max(self.max_active,len(h.prim))
            assert len(h.prim)<=width
        def start_gen(self,s):
            h=self.H[s.host]
            assert h.prim[s.id]>=s.ctx+TURN+EXTRA,(s.id,s.ctx,h.prim)
            super().start_gen(s)
            self.max_gen=max(self.max_gen,h.ngen)
        def resume_gen(self,s):
            h=self.H[s.host]
            assert h.prim[s.id]==FULL or (getattr(self,'rightsize',False) and h.prim[s.id]>=self.since[s.id]+TURN+EXTRA)
            super().resume_gen(s)
            self.max_gen=max(self.max_gen,h.ngen)
        def try_admit(self,s):
            try:
                if guard and self.now-s.t0>self.W['slo'] and not self.debt and self.active and len(self.live)>1:
                    open_count=sum(max(0,admit-len(h.prim)) for h in self.live.values() if h.present and not h.leaving)
                    room=1
                    if open_count>0:
                        from math import ceil
                        room=max(1,ceil(sum(self.p(h)*len(h.prim) for h in self.live.values() if h.present and not h.leaving)))
                    if 0<open_count<=room:
                        if self.guard_since is None:self.guard_since=self.now
                        # Bound the deferral to the time scale of the forecast divided by concurrency.
                        from decision import HORIZONS
                        duration=sum(HORIZONS)/(len(HORIZONS)*len(self.active))
                        duration*=max(1,len(self.active)**.5)
                        if self.now-self.guard_since<duration:
                            self.stat['deferrals']+=1
                            return False
                ok=super().try_admit(s)
                if ok:
                    self.guard_since=None
                    if s.id==self.overtaking:
                        self.stat['priority']+=1
                        self.bypass_count+=1
                    else:self.bypass_count=0
                    self.debt=self.bypass_count>=self.max_passes() if hasattr(self,'max_passes') else self.bypass_count>=1
                return ok
            finally:self.incoming.pop(s.id,None)
        def rank_receiver(self,h,s,hp,amt):
            if s.sb is None:
                k=self.free(h,True)//FULL
                peers=sum(self.S[i].host==hp.id for i in h.sb)
                gap=(self.free(h,False)-amt)/(1+len(h.sb))
                return (peers>=k,h.ngen>0,self.queue(h)>self.W['slo'], -gap, self.p(h), h.id)
            return super().rank_receiver(h,s,hp,amt)
        def choose_live(self,s,exclude,stay):
            x=s.calls[s.k][0]
            target=x+TURN+EXTRA
            assert target<=FULL
            dt=self.W['slo']-(self.now-s.t0 if stay is None else 0)
            t=self.g.t_replay(x)
            options=[]
            for h in self.live.values():
                here=h.id==stay
                if not h.present or h.leaving or h.id in exclude or s.id in h.sb:continue
                n=len(h.prim)-int(here)
                if not here and (n>=admit or any(i in self.growth for i in h.prim)):continue
                if not fits(h,s.id,target):continue
                from profile_cost import mixed
                lag=self.queue(h)+(mixed(x) if h.ngen else t)
                risk=self.p(h)
                score=(n,risk,lag)
                if s.id==self.overtaking and lag>dt:continue
                options.append(((lag>dt,*score,not here,h.id),h))
            return min(options,key=lambda a:a[0])[1] if options else None
        def initial(self,s,need,exclude):
            self.places+=1;self.pending_retention=None
            begin=perf_counter_ns()
            h=self.choose_live(s,exclude,None)
            if h:
                self.incoming[s.id]=s.calls[0][0]+TURN+EXTRA
            if self.scoring():
                self.tally.update(calls_made=1)
                self.plan_costs.append((perf_counter_ns()-begin)*1.e-6)
            return h
        def remap(self,s):
            source=self.H[s.host]
            self.drop_sb(s)
            h=self.choose_live(s,(),source.id)
            if not h or h.id==source.id:return
            self.release_primary(source,s.id)
            self.incoming[s.id]=s.calls[s.k][0]+TURN+EXTRA
            self.reserve(h,s,FULL)
            s.host=h.id;s.ctx=s.kv=0;s.epoch+=1
            if self.scoring():self.stat['remap']+=1
        def issue_call(self,s):
            if s.host not in self.live or s.rec is not None or s.ready is not None or s.xfer is not None:
                return super().issue_call(s)
            h=self.H[s.host]
            if s.kv<s.ctx and not s.calls[s.k][3]:return super().issue_call(s)
            x,reset=s.calls[s.k][0],s.calls[s.k][3]
            target=(0 if reset else s.ctx)+x+TURN+EXTRA
            assert target<=FULL
            if not fits(h,s.id,target):
                if s.id not in self.growth:self.growth[s.id]=(self.now,h.id)
                # Persist the actual issue time. No change in the deadline.
                s.state='think';s.pend=True
                return
            if s.id in self.growth:self.woke(s)
            self.incoming[s.id]=target
            assert self.issuing is None
            self.issuing=s.id
            try:return super().issue_call(s)
            finally:
                self.incoming.pop(s.id,None)
                self.issuing=None
        def woke(self,s):
            t,h=self.growth.pop(s.id)
            if self.scoring():self.delay_alloc.append(self.now-t)
        def session_lost(self,s,h):
            if s.id in self.growth:self.woke(s)
            return super().session_lost(s,h)
        def progress(self):
            if self.in_retry or not self.growth:return
            self.in_retry=True
            try:
                for i in list(self.growth):
                    s=self.S[i]
                    if s.host in self.live and not self.H[s.host].leaving:
                        assert s.pend and s.state=='think'
                        self.issue_call(s)
            finally:self.in_retry=False
        def drain_admit(self):
            self.progress()
            if guard and not self.debt and len(self.admit_q)>1 and self.overtaking is None and not any(k=='rec' for k,_ in self.admit_q):
                head=self.S[self.admit_q[0][1]]
                last=self.S[self.admit_q[-1][1]]
                if self.now-head.t0>self.W['slo'] and self.now-last.t0<self.W['slo']:
                    self.overtaking=last.id
                    try:
                        if self.try_admit(last):self.admit_q.pop()
                    finally:self.overtaking=None
            return super().drain_admit()
        def on_gend(self,sid,ep):
            super().on_gend(sid,ep)
            self.progress()
        def on_tick(self,a,b):
            self.progress()
            if self.admit_q:self.drain_admit()
            return super().on_tick(a,b)
        def summary(self,*args):
            assert not self.growth and not self.incoming
            z=super().summary(*args)
            z['pool_detail']=dict(self.stat,holds=len(self.delay_alloc),stalled=sum(self.delay_alloc),max_active=self.max_active,max_gen=self.max_gen)
            return z
    return Elastic
