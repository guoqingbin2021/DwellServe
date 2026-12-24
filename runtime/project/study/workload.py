"""Shared 8B inputs. This program has no external service dependencies."""
from pathlib import Path
import sys,os,datetime,json,random,collections,heapq,hashlib
from functools import lru_cache
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"v9_4"))
import replay as base
from replay import d,AgentCapacity,fingerprint,require
from chunks import table
from impulse import Impulse
import numpy as np
d.records=lru_cache(maxsize=5)(d.records)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def schedules(stage):
    assert stage in ("train","validation")
    trial=stage=="train"
    lo,hi=("2019-07-01","2019-11-01") if trial else ("2019-11-01","2020-03-01")
    start=2100000 if trial else 2200000
    out=[]
    for k,site in enumerate(("jpl","caltech","palo")):
        rows=d.records(site)
        days=collections.Counter(day for day,a,b,u in rows if a<=960<b)
        anext={day for day,a,b,u in rows}
        valid=[t for t in sorted(days) if lo<=t<hi and days[t]>=8 and datetime.date.fromisoformat(t).weekday()<4 and
               str(datetime.date.fromisoformat(t)+datetime.timedelta(days=1)) in anext]
        rng=random.Random(start+k)
        for j,date in enumerate(rng.sample(valid,8)):
            out.append(dict(site=site,day=date,seed=start+100*k+j,profile="8B",domain="trace",phase=stage,work_frac=.12))
    for shift in (False,True):
        for i in range(12):
            seed=start+500+i+100*int(shift)
            out.append(dict(site="synthetic",day=str(seed),seed=seed,slots=16,group_size=(1,4)[i%2],
                shift=shift,domain="shift" if shift else "regular",phase=stage,profile="8B",work_frac=.12))
    return out

def prepare(job):
    conf=dict(base.cfg0,profile="8B",arrival_s=16*3600,window_s=3600,drain_end_s=45*3600)
    old=d.shocks
    try:
        if job.get("shift"):
            d.shocks=lambda seed,n,k:base.irregular(seed,n,k) if seed==job["seed"] else old(seed,n,k)
        E,R,g,hosts,dw,dur,w,tasks=d.make_data(conf,job["phase"],job)
    finally:d.shocks=old
    if job["site"]=="synthetic":
        hosts=[(b,a,21600. if t==7200 else t,m,u) for b,a,t,m,u in hosts]
        w["t_end"]=21599
    else:
        tomorrow=str(datetime.date.fromisoformat(job["day"])+datetime.timedelta(days=1))
        for day,a,b,u in d.records(job["site"]):
            if day==tomorrow:hosts.append((0,86400.+a*60,86400.+b*60,a,u))
    g.t_pre=table.measured
    g.t_replay=lru_cache(maxsize=90000)(g.t_replay)
    w.update(tick=1,sb_chunk=1024,notice_zero=1.)
    return E,R,g,hosts,dw,dur,w,tasks,fingerprint([hosts,tasks])

def inject(sim,E,hosts,tasks):
    require(sim.W["notice_zero"]==1 and all(h.ntc==h.dep for h in sim.H),"notice")
    for i,(t,calls) in enumerate(tasks):
        sim.S[i]=E.Sess(i,"agent",calls,t)
        sim.push(t,"sarr",i)
    tied=collections.defaultdict(list)
    for h in sim.H:tied[h.dep].append(h.id)
    def mark(ids,_):
        for hid in ids:sim.H[hid].leaving=True
    sim.on_freeze=mark
    for t,ids in tied.items():
        if len(ids)>1:heapq.heappush(sim.ev,(t,-1,"freeze",tuple(ids),None))
    # Skip idle 1s callbacks before the first possible request. No credit is spent before admission.
    if sim.W['m0']>sim.W['t_start']:
        sim.ev=[(sim.W['m0'] if k=='tick' else t,i,k,a,b) for t,i,k,a,b in sim.ev]
        heapq.heapify(sim.ev)

def source_map(local):
    p=[HERE/q for q in local]+[ROOT/f/"local/plan.json"for f in ["v8_4"]]
    p+=[ROOT/"v5/datasets"/k for k in ["8B.json","agent.json","jpl.csv","caltech.csv","palo.csv"]]
    for f in ["v5/source_v4","v8_4","v9_4","v5/work/trace"]:p+=list((ROOT/f).glob("*.py"))
    p+=[ROOT/"v9_3/results/calibration"/k for k in ("plan.json","samples.jsonl")]
    return {x.relative_to(ROOT).as_posix():digest(x)for x in p}

