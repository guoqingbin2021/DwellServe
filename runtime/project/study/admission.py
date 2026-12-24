"""Single controller and ablations. Uses only the current event and the observed prefix."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from time import perf_counter
from profile_cost import factor,grid,mixed,economics
from workload import require
from trials import loss

def assignment(n,hids,edges):
    """First ready slot only. Max timely cardinality, then warm count, then least finish time."""
    if not edges:return {}
    index={hid:j for j,hid in enumerate(hids)}
    cardinal=(n+1)**2
    score=np.zeros((n,len(hids)+n),dtype=np.int64)
    for (i,hid),(warm,micros) in edges.items():
        assert 0<=micros<=1000000 and i<n
        score[i,index[hid]]=(cardinal+(n+1)*int(warm))*1000001-int(micros)
    a,b=linear_sum_assignment(score,maximize=True)
    return {int(i):hids[j] for i,j in zip(a,b)if score[i,j]>0}

def coexist(a,b):
    # Product of two empirical residual lifetime distributions.
    return sum(min(x,y) for x in a for y in b)/(len(a)*len(b))
class Measured:
    def kick(self,h):
        if h.run is not None or h.gone or not h.q or not h.ngen:return super().kick(h)
        assert self.P['disc']=='edf'
        head=min(h.q,key=lambda x:(x.kind=='sb',x.dl,x.seq))
        n=min(1024,head.n-head.done)
        old=self.W["beta_pre"]
        self.W["beta_pre"]=factor(n,head.p0+head.done)-1.
        try:return super().kick(h)
        finally:self.W["beta_pre"]=old

class Admission:
    def initial(self,s,need,exclude):
        if not self.rate_price:return super().initial(s,need,exclude)
        assert need==self.W["agent_ctx_cap"]+512
        self.places+=1
        x=s.calls[0][0]
        life=self.resid_life_samples(s)
        slack=self.W["slo"]-(self.now-s.t0)
        options=[]
        for h in self.live.values():
            if h.id in exclude or h.leaving or not h.present or s.id in h.sb or self.free(h,True)<need:continue
            q=self.queue(h)
            t=q+(mixed(x) if h.ngen else self.g.t_replay(x))
            risk=self.match(h,life,0.)
            # Co-resident time is capped in expectation at both sessions' lifetime.
            penalty=0.
            for sid in h.prim:
                if sid in self.active:
                    other=self.resid_life_samples(self.S[sid])
                    penalty+=self.unit*coexist(life,other)
            displaced=self.value_lost(h,need,q) if self.price_existing else 0.
            exposure=self.loss_prob*risk
            # Hard current-call deadline feasibility, then expected later misses.
            score=(t>slack,exposure+penalty+displaced,t,h.id)
            options.append((score,h))
        if not options:return None
        best=min(options,key=lambda v:v[0])[1]
        if self.scoring():
            self.c['admits']+=1
            self.c['cohost']+=int(bool(best.prim))
            self.c['relaxed']+=int(len(best.prim)>min(len(h.prim)for _,h in options))
            self.c['no_immediate']+=int(all(z[0]for z,h in options))
        return best

class Recovery:
    """Collect departures carrying the same observed timestamp. Never peek at the event heap."""
    def attach_group(self):
        self.pending=[]
        self.waiting=set()
        self.route=None
        self.dispatch=[]
        mark=self.on_freeze
        def freeze(ids,arg):
            assert not self.waiting and not self.pending
            mark(ids,arg)
            if self.reorder and sum(len(self.H[i].prim)for i in ids)>1:self.waiting=set(ids)
        self.on_freeze=freeze
    def on_hdep(self,hid,arg):
        if self.reorder and not self.waiting and len(self.H[hid].prim)>1:self.waiting={hid}
        if self.waiting:require(hid in self.waiting,'interleaved departure')
        ans=super().on_hdep(hid,arg)
        if self.waiting:
            self.waiting.remove(hid)
            if not self.waiting:self.flush()
        return ans
    def session_lost(self,s,h):
        if self.waiting:
            self.pending.append((s,h))
            return
        return super().session_lost(s,h)
    def pick_host(self,s,need,exclude=(),mode=None):
        if self.route is not None and self.route[0]==s.id:
            h=self.H[self.route[1]]
            require(h.present and not h.leaving and h.id not in exclude and s.id not in h.sb and self.free(h,True)>=need,'stale destination')
            self.c['cold_dispatch']+=1
            return h
        return super().pick_host(s,need,exclude,mode)
    def snapshot(self,s):
        ctx=s.ctx
        slack=self.W["slo"]
        incoming=0
        if s.state in ('gen','intr'):
            r=self.calls[self.index[s.id,s.k]]
            slack-=r[2]+r[4]
            if s.state=='gen':
                # Upper estimate from elapsed service; never inspect remaining output length.
                speed=min(self.g.t_dec(b,s.ctx)for b in (1,2))
                ctx+=int(max(0.,self.now-s.gen_start)/speed)
            else:slack-=self.now-s.stall_t
        elif s.state=='queued' or s.pend:
            slack-=self.now-s.call_t
            incoming=s.calls[s.k][0]
        return min(ctx,self.W['agent_ctx_cap']),slack,incoming
    def flush(self):
        start=perf_counter()
        entries,self.pending=self.pending,[]
        if not entries:return
        if self.scoring():
            self.c['groups']+=1
            self.c['batched']+=len(entries)
        entries.sort(key=lambda z:z[0].id)
        valid=[h for h in self.live.values() if h.present and not h.leaving and self.free(h,True)>=self.W['agent_ctx_cap']+512]
        valid.sort(key=lambda h:h.id)
        assert len({s.id for s,_ in entries})==len(entries)
        edges={}
        for i,(s,src) in enumerate(entries):
            ctx,slack,extra=self.snapshot(s)
            if slack<=0:continue
            for h in valid:
                iswarm=(s.sb==h.id and s.sb_len>0)
                if not iswarm and self.free(h,True)<max(self.W["agent_ctx_cap"]+512,self.W["agent_ctx_cap"]+1024):continue
                p=s.sb_len if iswarm else 0
                delay=self.backlog(h)
                if h.run is not None and h.run.kind=="sb":delay+=max(0.,h.busy_until-self.now)
                replay=mixed if h.ngen else self.g.t_replay
                t=delay+replay(ctx-p,p)+replay(extra,ctx)
                if t<=slack:edges[i,h.id]=(iswarm,round(t*1e6))
        matched=assignment(len(entries),[h.id for h in valid],edges)
        assert len(set(matched.values()))==len(matched)
        # Admit selected warm sessions before any cold reservation may evict one.
        def key(i):
            if i in matched:return (0 if edges[i,matched[i]][0]else 1,i)
            s=entries[i][0]
            return (2 if s.sb is not None and s.sb_len else 3,i)
        if self.scoring():
            self.c["matched"]+=len(matched)
            self.c["eligible"]+=len({k[0]for k in edges})
            self.c["first_round_warm"]+=sum(edges[i,h][0] for i,h in matched.items())
            self.c["no_slots"]+=int(not valid)
        self.dispatch.append((self.now,[(entries[i][0].id,k) for i,k in matched.items()]))
        for i in sorted(range(len(entries)),key=key):
            s,src=entries[i]
            dest=matched.get(i)
            if dest is not None:
                if not edges[i,dest][0]:
                    if s.sb is not None:self.drop_sb(s)
                    self.route=s.id,dest
                else:require(s.sb==dest and s.sb_len>0,'lost selected prefix')
            try:super().session_lost(s,src)
            finally:self.route=None
            if dest is not None:require(s.host==dest,'assignment not realized')
        if self.scoring():self.c["solver_us"]+=round(1e6*(perf_counter()-start))

