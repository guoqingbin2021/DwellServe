"""Policies for the local simulator. No access to the event heap, future prompts or departure times."""
from collections import defaultdict
from bisect import bisect_right
from functools import lru_cache
from math import ceil
from protocol import AgentCapacity
from scheduler import require
import development as d


@lru_cache(maxsize=5)
def history(site):
    train=defaultdict(list)
    if site=="synthetic":
        for seed in range(580000,580064):
            for _,start,end,*_ in d.shocks(seed,16,1):
                train[int(start//60)].append(end)
    else:
        for day,start,end,_ in d.records(site):
            if day<"2019-07-01":
                train[int(start//60)].append(end*60)
    return {k:sorted(row) for k,row in train.items()}


class Survival:
    def prob(self,h,horizons):
        # Conditional empirical exit distribution for the observed arrival cohort.
        key=int(h.arr//(60 if self.site=="synthetic" else 3600))
        row=history(self.site).get(key,())
        a=bisect_right(row,self.now)
        n=len(row)-a
        if n<12:return self.risk(h,horizons)
        return sum(bisect_right(row,self.now+x)-a for x in horizons)/(n*len(horizons))

    def match(self,h,life,load):
        return self.prob(h,life)+.008*load


def controller(E,spec,g,w,raw,job):
    if raw.startswith("life_"):
        from replay import d
        mode=raw[5:]
        if mode=="none":
            class Base(AgentCapacity,E.Sim):pass
            policy=spec.policy(E,"v6")
        elif mode.startswith("timer"):
            Base,policy=d.old_timer(E)
            w["tick"]=int(mode[5])
            if mode.endswith("large"):w["sb_chunk"]=1024
        else:
            Base,policy=controller(E,spec,g,w,mode,job)
        class Forecast(Survival,Base):
            site=job["site"]
        return Forecast,policy
    if raw=="timer1large":
        from replay import d
        w.update(tick=1,sb_chunk=1024)
        return d.old_timer(E)
    if raw.startswith("wake_"):
        from event import Wake
        w.update(tick=1,sb_chunk=1024)
        class Online(Wake,AgentCapacity,E.Sim):
            variant=raw[5:]
            site=job["site"]
        policy=dict(spec.policy(E,"v6"),trim=True,on_tick=lambda sim:sim.optimise())
        if "both" in raw:policy["on_turn_end"]=lambda sim,s:sim.insure(s)
        return Online,policy
    if raw.startswith("safe_"):
        from robust import Monitored
        w.update(tick=1,sb_chunk=1024)
        class Online(Monitored,AgentCapacity,E.Sim):
            variant=raw[5:]
            site=job["site"]
        return Online,dict(spec.policy(E,"v6"),trim=True,on_tick=lambda sim:sim.optimise())
    if raw.startswith("market_"):
        from market import Market
        w.update(tick=1,sb_chunk=1024)
        class Online(Market,AgentCapacity,E.Sim):
            variant=raw[7:]
            site=job["site"]
        return Online,dict(spec.policy(E,"v6"),trim=True,on_tick=lambda sim:sim.optimise())
    if raw.startswith("imp_"):
        from impulse import Impulse
        w.update(tick=1,sb_chunk=1024)
        class Online(Impulse,AgentCapacity,E.Sim):
            variant=raw[4:]
            site=job["site"]
        policy=dict(spec.policy(E,"v6"),trim=True,on_tick=lambda sim:sim.optimise())
        return Online,policy
    raise ValueError(raw)



