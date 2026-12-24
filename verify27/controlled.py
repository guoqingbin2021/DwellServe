"""Small live policy driver. Uses the frozen classes and a synchronous single-round device adapter."""
from pathlib import Path
import json,time,sys,math,collections,inspect,os,contextlib,hashlib
from unittest.mock import patch
Q=Path(__file__).resolve().parent
sys.path.insert(0,str(Q))
from panel import rd,ARMS,ORIG,OFF,ftrack,sw,JOBS,FAC
from post import read
def spec(case,arm):
    return dict(case=case,arm=arm,failed=case%3,clients=3 if case<3 else 5)
def schedule():
    modes=['Joint','Load-off','Load','Joint-off']
    return [spec(i,u) for i in range(6)for u in modes[i%4:]+modes[:i%4]]
def length(i):return [2688,5632,8320][i%3]
def adapt(parent):
    class Device(parent):
        def run(self,until):
            # Evaluate real completions explicitly, ignoring simulated timers.
            self.now=self.W['m0'];self.ev.clear()
            self.record=[];self.zero=self.now
            for h in self.H:
                if h.id not in self.live:self.on_harr(h.id,None)
            return self
        def kick(self,h):
            # GPU worker availability is signalled by the previous round.
            return
        def drop_sb(self,s):
            if s.sb is not None and hasattr(self,'record'):
                self.record.append([self.now-self.zero,'release',s.id,s.sb,s.sb_len])
            return super().drop_sb(s)
        def purchase(self,s,h,p,mode):
            before=self.gpu_us
            ok=super().purchase(s,h,p,mode)
            self.record.append([self.now-self.zero,'offer',s.id,h.id,p,mode,self.gpu_us-before,bool(ok),self.mass])
            return ok
        def reserve(self,h,s,n):
            a=super().reserve(h,s,n)
            if hasattr(self,'record'):self.record.append([self.now-self.zero,'primary',s.id,h.id,n])
            return a
    return Device
@contextlib.contextmanager
def setup(job):
    j=JOBS[0];rd.swap_table()
    b,h,p=rd.supply(j,4);b=list(b);E=b[0];w=b[6];t=w['m0']
    hostidx=[i for i,v in enumerate(b[3])if v[1]<=t<v[2]-180][:3]
    assert len(hostidx)==3
    b[3]=[b[3][i]for i in hostidx]
    ids=dict(zip(hostidx,range(3)))
    def sub(d):return {(ids[i],m):v for (i,m),v in d.items()if i in ids}
    b[7]=[(t,[(length(i)-640,128,0.,False,False),(512,384,0.,False,False)])for i in range(job['clients'])]
    a=job['arm'];h=sub(h);p=sub(p)
    grid=[20,*rd.churn.plan['grid']['base'][1:]]
    driver=rd.d.v.t.d
    with rd.clocks(b),patch.object(rd.d.v.t.decision,'scores',lambda seed:h),patch.dict(rd.d.v.t.GRID,{'m20':tuple(grid[:3])}),patch.dict(rd.churn.plan['grid'],{'fixed':grid}),patch.object(rd.d.base,'trace',rd.audit_loan.trace):
        with patch.object(ftrack,'incremental',OFF if a.endswith('-off')else ftrack.incremental):
            cls=rd.graphservice(rd.fallback(rd.runner.controller(j,FAC[a.removesuffix('-off')],p,{},'replay_day'),E.Job,'off'))
        cls=adapt(rd.audit_loan.trace(rd.d.watch(cls,{})))
        sim=driver.runone(j,b,'base.full',cls,truncate=t)
        assert len(sim.live)==3 and len(sim.S)==job['clients']
        sim.source=hostidx
        yield sim
def dump(s):
    return {'workers':[(h.id,h.prim,h.sb,h.ngen,[(j.kind,j.sid,j.p0,j.n,j.done,j.seq)for j in h.q]) for h in s.live.values()],
            'sessions':[(u.id,u.host,u.state,u.ctx,u.kv,u.k,u.sb,u.sb_len)for u in s.S.values()]}
if __name__=='__main__':
    with setup(spec(4,'Joint'))as sim:
        for i in sim.S:sim.on_sarr(i,None)
        print(dump(sim))
        print(sim.P['limit'],sim.W['work_frac'],sim.credit_n)
