"""Fit-only evaluation of outstanding suffix and streaming assumptions."""
import batch_contract as b
from batch_contract import Bulk,lab,d,ROOT
from profile_cost import mixed,solo
from live_check import Charged
from functools import lru_cache
from time import perf_counter_ns
import sys
# Budget estimate for an interrupted call, conditional on one already dispatched chunk
# overlapping its notification. No future arrival, no extra completion promise.
@lru_cache(100000)
def menu(lo,end,tail,cohost):
    f=mixed if cohost else solo
    opts=list(range(lo,end,1024))+[end]
    stop=min(12000,end+tail)
    return tuple((sum(f(min(1024,stop-z),z) for z in range(p,stop,1024)),
                 sum(solo(min(1024,p-z),z) for z in range(lo,p,1024)),p)for p in opts)
def pick(rows,allow):
    # First minimize estimated deadline excess; then prefill service and memory.
    return min(rows,key=lambda r:(max(0.,r[0]-allow),r[1],r[2]))[2]
class Cover(Bulk):
    def depth(self,s,h):
        if self.style_bulk=='fuse':
            if s.state=='think' and s.sb is not None and self.spans[s.id] and s.sb_len>=self.spans[s.id][-1][0]:
                return s.sb_len
            return s.ctx
        assert self.style_bulk=='budget'
        t=max(self.delays)
        if s.state=='gen':spent=self.W['slo']-self.admission_slack(s)
        elif s.state=='queued':
            src=self.H[s.host];n=s.calls[s.k][0]
            # The prompt is accepted, but its prefill has not finished.
            spent=self.now-s.call_t+(mixed(n,s.ctx-n) if src.ngen else self.g.t_replay(n,s.ctx-n))
        else:spent=0.
        # Never use an unseen next prompt. Coalesce a completed output with the next
        # input only when one further chunk of work would fit the estimate.
        reserve=1024 if s.state=='think' else 512
        gap=self.W['slo']-spent-max(t,self.queue(h))
        rows=menu(s.sb_len,s.ctx,reserve,True)
        return pick(rows,gap)
class NoLog(Charged):
    horizon=False
    blocking=0.
    enabled=False
    placement_policy='original'
    def select_size(self,s):return 0
    def begin_copy(self,s):pass
    def summary(self,*args):
        r=super().summary(*args)
        assert not r['charged_network_gb'] and not r['network_checks']
        return r
def controller(arm):
    p,q=arm.split('_')
    if q not in ('quiet','budget','fuse'):return b.controller(arm)
    class Model(NoLog if q=='quiet' else Cover):
        reset_mode=p
        style_bulk=q
        append_fee=d.append_cost()
    return Model
ARMS=[p+'_'+q for p in ['off','risk','load'] for q in ['quiet','fuse','budget']]
NOTE="""Development only. Quiet strict comparator reconstructs previous output spans serially, no live ACKs or stream costs. Bulk fuse postpones extending a complete prompt with output-only increments until new input. Budget minimizes predicted excess under one co-scheduled decode using experimental block measurements, then service then positions. Gen reserves 512 known output positions as capacity, think reserves one potential new chunk. All arms same 17 dates/seeds, deadlines, workload, risk model and costs. Compare all performance and consumption. No independent data or changes to workload."""
def one(x):
    j,a=x
    p=ROOT/'mechanism'/f"{j['seed']}-{a}.json.gz"
    if not p.exists():
        z=lab.compare(j,controller(a));z['arm']=a
        d.savez(p,z)
if __name__=='__main__':
    jobs=lab.tasks()
    b.phase(ROOT/'mechanism',jobs,ARMS,NOTE,['deadline_cover.py'])
    d.batch([(j,a)for j in jobs for a in ARMS],one,18)

