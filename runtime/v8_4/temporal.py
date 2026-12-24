"""Time semantics shared by every arm in the zero-notice stress simulator."""
import heapq
from scheduler import require


def calendar(sim, ctl):
    require(sim.W["notice_zero"] == 1 and sim.W["t_start"] == 0, "zero-notice stress only")
    require(all(h.ntc == h.dep for h in sim.H), "advance warning needs separate policy")
    # A departure is visible only at the same timestamp as its notice.
    # Mark all simultaneous victims unavailable before a single recovery can run.
    groups={}
    for t,seq,kind,h,b in sim.ev:
        if kind=="hntc":
            groups.setdefault(t,[]).append(h)
    def freeze(ids,unused):
        for hid in ids:
            sim.H[hid].leaving=True
    sim.on_freeze=freeze
    for t,ids in groups.items():
        if len(ids)>1:
            heapq.heappush(sim.ev,(t,-1,"freeze",tuple(ids),None))
    if ctl is not None and ctl.mode in ("scan","branch"):
        def end(bucket,unused):
            ctl.close(bucket)
        sim.on_bucket_end=end
        for t in range(30,sim.W["m1"]+1,30):
            heapq.heappush(sim.ev,(t,-2,"bucket_end",t//30-1,None))


def separated(cfg,old):
    def values(z):
        seeds=[j["seed"] for sec in z["sections"].values() for j in sec["jobs"]]
        return [seed+offset for seed in seeds for offset in (0,2000,31000,40000)]
    now=values(cfg)
    require(len(set(now))==len(now),"internal seed alias")
    prior={j for p in old for j in values(p)}
    require(not prior.intersection(now),"reused seed or derived stream")
    require(set(cfg["sections"]["train"]["task_keys"]).isdisjoint(
            cfg["sections"]["validation"]["task_keys"]),"issue family overlap")

