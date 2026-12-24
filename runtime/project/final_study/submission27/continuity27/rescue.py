"""Ready receiver assignment. The bounded loan is exposed only to a verified warm promotion."""
from time import perf_counter_ns
from elastic import FULL,TURN,EXTRA,fits
from profile_cost import factor,mixed
from admission import Recovery,assignment

def estimate(sim,s,h,warm):
    # Snapshot physical work at dispatch, excluding the historical all-output debit.
    ctx,left,extra=Recovery.snapshot(sim,s)
    lo=s.sb_len if warm else 0
    ack=0
    if s.state=='intr' and s.id in sim.frozen:
        pos,n,k,dest=sim.frozen[s.id]
        assert pos+n==ctx and lo<=pos
        if warm and dest==h.id:ack=k
        ctx=pos
        left-=(n-ack)*sim.rate*(max(1.,factor(1,pos)) if h.ngen else 1.)
    if left<=0 or lo>ctx:return None
    cost=sim.backlog(h)
    if h.run and h.run.kind=='sb':cost+=max(0.,h.busy_until-sim.now)
    for at,n,serial in sim.edges(s,lo,ctx):
        if serial:cost+=n*sim.rate*(max(1.,factor(1,at)) if h.ngen else 1.)
        else:cost+=mixed(n,at) if h.ngen else sim.g.t_pre(n,at)
        if cost>left:return None
    if extra:cost+=mixed(extra,ctx) if h.ngen else sim.g.t_replay(extra,ctx)
    if cost>left:return None
    # Priority by residual slack, capped only for quantization at one microsecond.
    return round(1.e6*(sim.W['slo']-left+cost))

def verified(parent,loan):
    class Dispatch(parent):
        def attach_group(self):
            super().attach_group()
            self.claim=None
            self.routing=False
            self.cold=False
            self.match_ns=[]
        def size_claim(self,s,h):
            if not loan and len(h.prim)>=2:return FULL
            if (getattr(self,'rightsize',False) and s.sb==h.id and s.sb_len>0 and s.state=='intr'
                    and s.id in self.since and len(h.prim)<3 and s.id not in h.prim):
                target=self.since[s.id]+TURN+EXTRA
                assert target<=FULL and target>=s.ctx+EXTRA
                if fits(h,s.id,target):return target
            return FULL
        def bud(self,s,tok):
            if self.routing and self.claim is not None and self.claim==s.sb and not self.cold:
                return self.size_claim(s,self.H[self.claim])
            return super().bud(s,tok)
        def free(self,h,evict_ok):
            x=super().free(h,evict_ok)
            if evict_ok and len(h.prim)>=2 and (self.cold or (self.routing and (not loan or self.claim!=h.id))) and self.issuing not in h.prim:
                return min(x,FULL-1)
            return x
        def start_recovery(self,s,urgent):
            self.cold=True
            try:return super().start_recovery(s,urgent)
            finally:self.cold=False
        def on_window_close(self,a,b):
            self.routing=True
            try:
                if len(self.pending)==1:
                    s,_=self.pending[0]
                    if s.sb in self.live and s.sb_len and estimate(self,s,self.H[s.sb],True) is not None:
                        self.claim=s.sb
                return super().on_window_close(a,b)
            finally:
                self.claim=None;self.routing=False
        def flush(self):
            t=perf_counter_ns()
            rows,self.pending=sorted(self.pending,key=lambda x:x[0].id),[]
            if not rows:return
            valid=sorted((h for h in self.live.values() if h.present and not h.leaving),key=lambda h:h.id)
            graph={}
            for i,(s,src) in enumerate(rows):
                for h in valid:
                    warm=(h.id==s.sb and s.sb_len>0)
                    if len(h.prim)>=2 and (not loan or not warm):continue
                    if super().free(h,True)<(self.size_claim(s,h) if warm else FULL+512):continue
                    value=estimate(self,s,h,warm)
                    if value is not None:graph[i,h.id]=warm,value
            match=assignment(len(rows),[h.id for h in valid],graph)
            assert len(set(match.values()))==len(match)
            self.match_ns.append(perf_counter_ns()-t)
            self.dispatch.append((self.now,[(rows[i][0].id,k)for i,k in match.items()]))
            if self.scoring():
                self.stat['batches']+=1;self.stat['match']+=len(match)
                self.stat['warm_match']+=sum(graph[i,k][0] for i,k in match.items())
            def order(i):
                if i in match:return (int(not graph[i,match[i]][0]),i)
                return (2 if rows[i][0].sb_len else 3,i)
            for i in sorted(range(len(rows)),key=order):
                s,src=rows[i]
                m=match.get(i)
                if m is not None:
                    if graph[i,m][0]:
                        assert s.sb==m and s.sb_len>0
                        self.claim=m
                    else:
                        self.drop_sb(s)
                        self.route=s.id,m
                try:super(Recovery,self).session_lost(s,src)
                finally:self.claim=None;self.route=None
                if m is not None:assert s.host==m
            if self.scoring():self.c['solver_us']+=round((perf_counter_ns()-t)*.001)
        def summary(self,*a):
            self.stat['solve_max_ms']=max(self.match_ns,default=0)/1e6
            return super().summary(*a)
    return Dispatch
