"""Keep new primary placement separate from cold recovery. All policies share the event accounting."""
from workload import collections,require,np,fingerprint,inject
from time import perf_counter
class Observe:
    def __init__(self,*args):
        self.admitting=None
        self.c=collections.Counter()
        self.exits={}
        self.open_recovery=collections.defaultdict(list)
        self.cost_times=[]
        self.tick_times=[]
        self.picks=[]
        self.planlog=[]
        super().__init__(*args)

    def scoring(self):
        return self.W['m0']<=self.now<self.W['m1']

    def try_admit(self,s):
        require(self.admitting is None,"nested admission")
        self.admitting=s.id
        try:return super().try_admit(s)
        finally:self.admitting=None

    def initial(self,s,need,exclude):
        return super().pick_host(s,need,exclude=exclude,mode=self.first)

    def pick_host(self,s,need,exclude=(),mode=None):
        if self.admitting==s.id and s.id not in self.active:
            tic=perf_counter()
            dest=self.initial(s,need,exclude)
            if self.scoring():self.cost_times.append(1000*(perf_counter()-tic))
            if dest is not None:self.picks.append((self.now,s.id,dest.id))
            return dest
        self.c["cold_dispatch"]+=1
        return super().pick_host(s,need,exclude=exclude,mode="least")

    def on_hdep(self,hid,arg):
        if self.scoring():
            self.exits[hid]={"t":self.now,"host":hid,"loss":[]}
        super().on_hdep(hid,arg)
        # After shrink restore the pool quota before any new standby offer.
        limit=int(self.P["limit"]*len(self.live)*self.g.cap)
        if self.mass>limit:
            for _,sid in sorted((n,k) for v in self.live.values()for k,n in v.sb.items()):
                self.drop_sb(self.S[sid])
                self.evictions+=1
                if self.mass<=limit:break
        require(self.mass<=limit,"pool shrink")

    def session_lost(self,s,h):
        if not self.scoring():return super().session_lost(s,h)
        rec=dict(t=self.now,sid=s.id,k=s.k,state=s.state,ready=None,prefix=s.sb_len,
            target=s.sb,busy=s.sb_busy,old_ctx=s.ctx,
            usable=bool(s.sb is not None and s.sb_len>0 and not self.H[s.sb].leaving and self.free(self.H[s.sb],True)>=self.bud(s,s.ctx+512)))
        self.exits[h.id]["loss"].append(rec)
        self.open_recovery[s.id].append(rec)
        prom=self.prom
        super().session_lost(s,h)
        rec["promoted"]=self.prom>prom
        rec["context"]=s.ctx
        rec["resume_host"]=s.host

    def restored(self,s):
        for event in self.open_recovery.pop(s.id,[]):
            event['ready']=self.now-event['t']
    def after_state_ready(self,s):
        if s.kv>=s.ctx:self.restored(s)
        return super().after_state_ready(s)
    def start_gen(self,s):
        self.restored(s)
        return super().start_gen(s)
    def on_tick(self,a,b):
        if self.now>=self.W["m1"] and not self.active and not self.admit_q:return
        t=perf_counter()
        super().on_tick(a,b)
        if self.scoring():self.tick_times.append(1000*(perf_counter()-t))
        require(self.mass<=self.P["limit"]*len(self.live)*self.g.cap+1e-6,"quota")
    def enqueue(self,h,j):
        if j.kind=="sb":
            s=self.S[j.sid]
            require(j.p0+j.n<=s.ctx and s.host!=h.id and s.sb==h.id,"uncommitted")
            bucket=int((self.now-self.W["t_start"])//30)
            require(self.budget_use[bucket]<=self.W["work_frac"]*30*len(self.live)+1e-8 and self.credit>=-1e-9,"work")
            if self.scoring():
                self.c["sb_issued"]+=1
                self.c["partial_offers"]+=int(j.p0+j.n<s.ctx)
                self.planlog.append((self.now,s.id,h.id,j.p0,j.n))
        return super().enqueue(h,j)

    def summary(self,job,arm,mem,work,signature,R,duration):
        w=self.W
        m=R.metrics(self,w)
        require(not (self.demands-set(self.index)) and not self.admit_q and not self.open_recovery and
            all(s.state=='done'for s in self.S.values()) and self.peak<=self.g.cap,"unfinished")
        require(m['seen']==len(self.S)==len(self.picks)==len({i for _,i,_ in self.picks}),"cohort")
        require(m['standby_mem']<=mem/100+1e-7,"mem")
        if not mem:require(self.gpu_sb==0 and not self.created,"zero control")
        anybad=set()
        bad=set()
        calls=[]
        for t,_,p,a,stall,sid in self.calls:
            if not w["m0"]<=t<w["m1"]:continue
            calls.append((p,stall,a))
            if p+stall>w['slo']:
                anybad.add(sid)
                if a:bad.add(sid)
        require(len(bad)==m["bad"],"D mismatch")
        loss=[]
        nonempty=[]
        for ex in self.exits.values():
            for e in ex["loss"]:
                t,_,p,a,stall,sid=self.calls[self.index[e["sid"],e["k"]]]
                require(a and e["ready"] is not None,"unattributed loss")
                e.update(scored=w["m0"]<=t<w["m1"],ttft=p,stall=stall,within=p+stall<=w["slo"])
                loss.append(e)
            if ex["loss"]:
                nonempty.append(sum(z['within'] for z in ex["loss"])/len(ex["loss"]))
        q=lambda z,p:float(np.quantile(z,p)) if z else None
        return dict(**job,arm=arm,mem=mem,work=work,digest=signature,N=len(self.S),D=len(bad),A=len(anybad),
            H=self.gpu_sb/3600,R=self.gpu_rec/3600,G=m["goodput_gpu_h"],mean_mem=100*m["standby_mem"],
            peak=self.peak,evict=self.evictions,delay_p99=m['p99'],ttft_p99=q([t for t,s,a in calls],.99),
            calls=len(calls),wait_p99=q(list(self.wait.values()),.99),loss=len(loss),exits=len(self.exits),
            exposed_exits=len(nonempty),onsite=sum(nonempty),within=sum(e['within']for e in loss),
            ready1=sum(e["ready"]<=1. for e in loss),promoted=sum(e['promoted']for e in loss),
            ready_p50=q([e["ready"]for e in loss],.5),ready_p95=q([e["ready"]for e in loss],.95),
            switch_time_ms=q(self.cost_times,.99),tick_time_ms=q(self.tick_times,.99),wall=duration,
            place_hash=fingerprint(self.picks),plan_hash=fingerprint(self.planlog),counts=dict(self.c),
            exits_detail=list(self.exits.values()))

def run_one(job,pack,arm,mem,work,factory):
    E,R,g,hosts,dw,dur,w,tasks,signature=pack
    w=dict(w,work_frac=work/100)
    Parent,policy,first=factory(E,arm,job,w)
    class Sim(Observe,Parent):pass
    Sim.first=first
    Sim.site=job["site"]
    sim=Sim(g,hosts,dw,None,dur,dict(policy,on_notice=E.noop,limit=mem/100),w,job["seed"])
    inject(sim,E,hosts,tasks)
    t=perf_counter()
    sim.run(w["t_end"])
    return sim.summary(job,arm,mem,work,signature,R,perf_counter()-t)

