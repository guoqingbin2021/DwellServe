"""Offline paired evaluation. The simulator receives real exogenous traces, controllers do not."""
from pathlib import Path
import sys,json,os,time,hashlib,collections,heapq
ROOT=Path(__file__).resolve().parent
PRE=ROOT.parent/"v8_4"
sys.path.insert(0,str(PRE))
import development as d
from protocol import Protocol,AgentCapacity,attach,fingerprint
from envelope import Slack
from hybrid import Limits
from temporal import calendar
from scheduler import require
from concurrent.futures import ProcessPoolExecutor
cfg0=d.load(PRE/"local/plan.json")


def stress(start,n,profile="8B",slots=16):
    return [dict(day=f"stress-{start+i}",site="synthetic",seed=start+i,work_frac=(.01,.12)[i%2],
        slots=slots,group_size=(1,4)[(i//2)%2],profile=profile) for i in range(n)]


class Audit:
    def __init__(self,*args):
        self.c=collections.Counter()
        self.why={}
        self.tick_us=[]
        self.sb_book=0
        super().__init__(*args)

    def on_tick(self,a,b):
        started=time.perf_counter_ns()
        super().on_tick(a,b)
        if self.W["m0"]<=self.now<self.W["m1"] and not self.now%1:
            self.tick_us.append((time.perf_counter_ns()-started)/1000)

    def on_chunk(self,hid,arg):
        j,n=arg
        if self.H[hid].run is j and j.kind=="rec" and j.dest=="copy" and self.S[j.sid].rec!=hid:
            self.c["orphan_chunks"]+=1
        return super().on_chunk(hid,arg)

    def session_lost(self,s,h):
        if self.W["m0"]<=self.now<self.W["m1"]:
            warm=s.sb is not None and not self.H[s.sb].leaving and self.free(self.H[s.sb],True)>=self.bud(s,s.ctx+512)
            tie=s.sb is not None and self.H[s.sb].leaving
            status="warm" if warm and s.sb_len else ("correlated" if tie else "cold")
            state=s.state
            spent=0
            if state=="gen":
                row=self.calls[self.index[s.id,s.k]]
                spent=row[2]+row[4]
            if state=="queued":spent=self.now-s.call_t
            self.why[s.id,s.k]=state+"_"+status+("_late" if spent>self.W["slo"] else "")
            self.c["loss_"+state+"_"+status]+=1
            self.c["loss_total"]+=1
            self.c["loss_noplace"]+=int(not any(not v.leaving and self.free(v,True)>=self.bud(s,s.ctx+1024) for v in self.live.values()))
            if warm:self.c["loss_warm_prefix"]+=s.sb_len
            self.c["loss_ctx"]+=s.ctx
        return super().session_lost(s,h)

    def summary(self):
        bad=set()
        anybad=set()
        served=set()
        for (sid,k),i in sorted(self.index.items(),key=lambda z:z[1]):
            t,_,p,a,stall,_=self.calls[i]
            if not self.W["m0"]<=t<self.W["m1"]:continue
            served.add(sid)
            if p+stall<=self.W["slo"]:continue
            anybad.add(sid)
            if a and sid not in bad:
                bad.add(sid)
                self.c["bad_"+self.why.get((sid,k),"unclassified")]+=1
                self.c["stall_late"]+=int(stall>0)
                self.c["prefill_late"]+=int(p>self.W["slo"])
        return bad,anybad,served


def irregular(seed,slots,group):
    import random
    rng=random.Random(seed+903000)
    out=[]
    for k in range(slots//group):
        # Same number of departures, different clock, at least 40 seconds of separation.
        t=sorted(rng.sample(range(80,1090),3))
        t=[z+40*i for i,z in enumerate(t)]
        for _ in range(group):
            start=0
            for x in t+[7200]:
                out.append((k,float(start),float(x),start//60,""))
                start=x+15
    return out


def run(arg):
    job,arm,phase=arg
    conf=dict(cfg0,profile=job["profile"])
    if job.get("evening"):
        conf.update(arrival_s=16*3600,window_s=3600,drain_end_s=45*3600)
    from chunks import table
    require(job["profile"]=="8B","only 8B measured")
    old=d.shocks
    try:
        if job.get("shift"):
            d.shocks=lambda seed,n,k:irregular(seed,n,k) if seed==job["seed"] else old(seed,n,k)
        E,R,g,hosts,dw,dur,w,tasks=d.make_data(conf,phase,job)
    finally:d.shocks=old
    if job["site"]=="synthetic":
        hosts=[(b,a,21600. if t==7200 else t,m,u) for b,a,t,m,u in hosts]
        w["t_end"]=21599
    if job.get("evening"):
        import datetime
        tomorrow=str(datetime.date.fromisoformat(job["day"])+datetime.timedelta(days=1))
        for day,a,b,u in d.records(job["site"]):
            if day==tomorrow:hosts.append((0,86400.+a*60,86400.+b*60,a,u))
    g.t_pre=table.measured
    raw=arm.removeprefix("legacy_")

    if raw.startswith("blend_"):
        from chunks import Balanced
        from types import SimpleNamespace
        raw=raw[6:]
        class Metered(Balanced,E.Sim):pass
        E=SimpleNamespace(**vars(E))
        E.Sim=Metered
    spec=Protocol(tuple(Slack(*v) for v in conf["intervals"]),conf["risk_s"],conf["memory_limit"],
              "development",fingerprint(conf["hashes"]),window_us=conf["window_us"],limits=Limits(2048,12000))
    if raw in ("v6large","shortlarge"):
        raw=raw[:-5]
        w["sb_chunk"]=1024
    if raw=="timer768":
        raw="timer1"
        w["sb_chunk"]=768
    if raw in ("timer1","timer5"):
        base,policy=d.old_timer(E)
        w["tick"]=int(raw[-1])
    elif raw=="none":
        class Bare(AgentCapacity,E.Sim):
            pass
        policy=spec.policy(E,"v6")
        base=Bare
    elif raw in ("v6","short","refill"):
        base=attach(spec,E.Sim,E.Job,raw)
        policy=spec.policy(E,raw)
    else:
        from design import controller
        base,policy=controller(E,spec,g,w,raw,job)
    if job.get("chunk"):
        w["sb_chunk"]=int(job["chunk"])
    if not arm.startswith("legacy_"):
        require(w["notice_zero"]==1,"only zero notice")
        policy=dict(policy,on_notice=E.noop)
    class Observed(Audit,base):pass
    sim=Observed(g,hosts,dw,None,dur,policy,w,job["seed"])
    digest=fingerprint([hosts,[h.ntc for h in sim.H],tasks])
    for i,(t,calls) in enumerate(tasks):
        sim.S[i]=E.Sess(i,"agent",calls,t)
        sim.push(t,"sarr",i)
    if job["site"]=="synthetic":
        calendar(sim,None)
    else:
        sets=collections.defaultdict(list)
        for h in sim.H:sets[h.dep].append(h.id)
        def mark(ids,_):
            for i in ids:sim.H[i].leaving=True
        sim.on_freeze=mark
        for t,ids in sets.items():
            if len(ids)>1:heapq.heappush(sim.ev,(t,-1,"freeze",tuple(ids),None))
    start=time.perf_counter()
    sim.run(w["t_end"])
    m=R.metrics(sim,w)
    bad,late,served=sim.summary()
    require(m["seen"]==len(served) and m["bad"]==len(bad),"score mismatch")
    if any(s.state!="done" for s in sim.S.values()):
        print(arm,job["seed"],[(s.id,s.state,s.host,s.rec,s.pend,s.ctx,s.k,len(s.calls),s.kv,s.ready,s.epoch,s.call_t) for s in sim.S.values() if s.state!="done"],sim.admit_q,sim.demands-set(sim.index),flush=True)
    require(sim.peak<=g.cap and not (sim.demands-set(sim.index)) and all(s.state=="done" for s in sim.S.values()),"incomplete")
    if hasattr(sim,"verified_outcome"):
        require(abs(sim.verified_outcome["executed_hours"]*3600-sim.gpu_sb)<1e-5,"integral")
    require(served==set(sim.S),"unscored requests")
    require(not sim.c.get("orphan_chunks") or arm.startswith("legacy_"),"orphan copy")
    extra=getattr(sim,"event_us",[])
    return dict(**job,arm=arm,event_p99_us=sorted(extra)[int(.99*len(extra))] if extra else 0,
          event_count=len(extra),chunk_n=w["sb_chunk"],tick_max_us=max(sim.tick_us,default=0),
          tick_p99_us=sorted(sim.tick_us)[int(.99*len(sim.tick_us))] if sim.tick_us else 0,phase=phase,digest=digest,ids=fingerprint(sorted(served)),offered=len(tasks),
          seen=len(served),D=len(bad),H=sim.gpu_sb/3600,A=len(late),G=m["goodput_gpu_h"],R=sim.gpu_rec/3600,
          peak=sim.peak,memory=m["standby_mem"],p99=m["p99"],calls=m["calls"],evictions=sim.evictions,
          elapsed=time.perf_counter()-start,counts=sim.c)


def execute(name,jobs,arms,phase="train",workers=12):
    path=ROOT/"data"/name
    path.mkdir(exist_ok=False)
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")}
    plan=dict(phase=phase,jobs=jobs,arms=arms,hashes=hashes,source=cfg0["hashes"],cloud=False)
    d.write(path/"plan.json",plan)
    for p in ROOT.glob("*.py"):(path/p.name).write_bytes(p.read_bytes())
    with ProcessPoolExecutor(max_workers=workers) as pool,(path/"rows.jsonl").open("x") as f:
        data=[]
        for r in pool.map(run,[(j,a,phase)for j in jobs for a in arms]):
            data.append(r)
            f.write(json.dumps(r,allow_nan=False)+"\n")
            f.flush()
            if len(data)%len(arms)==0:
                group=data[-len(arms):]
                require(len({(x["digest"],x["ids"],x["seen"],x["offered"]) for x in group})==1,"cohort drift")
                print(r["seed"],[y["D"] for y in group],flush=True)
    report(data)


def report(data):
    for a in dict.fromkeys(r["arm"] for r in data):
        sub=[r for r in data if r["arm"]==a]
        print(a,len(sub),*[round(sum(r[k] for r in sub)/(len(sub) if k=="G" else 1),5) for k in ("seen","D","H","A","G","R")])
        c=collections.Counter()
        for r in sub:c.update(r["counts"])
        print(dict(c))


if __name__=="__main__":
    execute("base",stress(301000,8),["none","legacy_v6","v6","timer1","short"])



