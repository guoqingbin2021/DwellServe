"""Repair a replica only with residual resources after the existing schedule.
Confirmed input boundary is atomic; 1/2/4-position packets have at most one outstanding ACK.
The last position of each prior generation is always computed locally."""
from continuity_confirm import *
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from commit_state import UNIT
import numpy as np
from time import perf_counter_ns
from service import profile

@lru_cache(32)
def packet_table(speed):
    a=[(0.,0.,0)]
    for n in range(1,12001):
        a.append(min((a[n-k][0]+2*profile()[k]+2*k*UNIT*8/(speed*1.e6),
                      a[n-k][1]+2*profile()[k],k) for k in (1,2,4) if k<=n))
    return a

@dataclass
class Pipe:
    source:int
    receiver:int
    segments:dict
    at:int=0
    # 'at' counts placed but still invisible positions of an input chunk.
    arrived:int=0
    in_flight:bool=False

class Repair(Continuity):
    mode='ehp'
    early=True
    horizon=True
    gated=False
    location='bound'
    target_mode='full'
    threshold=1.
    mem_pct=20
    compute_pct=12
    speed=100
    def attach_group(self):
        super().attach_group()
        self.offer=None
        self.repair_times=[]
        self.extra_bytes=0
        self.measured_repair=0.
    def repair_route(self,s):
        # Only previously generated positions are transmitted in split mode.
        # For copy, preserve every original input boundary until its full ACK.
        start=s.sb_len;end=s.ctx;path={}
        fees=0.;eta=0.;old=0;wire=0
        table=packet_table(self.speed)
        for at,n,gen in self.edges(s,start,end):
            old+=n if gen else 0
            q=(n-1 if gen else n)
            send= q if (self.route_mode=='copy' or (self.route_mode=='split' and gen)) else 0
            if send:
                duration,fee,_=table[send]
                path[at]=(send,gen)
                eta+=duration;fees+=fee;wire+=send
            rest=n-send
            if rest:
                t=self.rate*rest if gen else self.g.t_pre(rest,at+send)
                eta+=t;fees+=t
        if old*self.rate<=self.threshold:return None
        # Prepay the maximum standalone GPU charge for BOTH endpoints plus all rebuilds.
        # The wire itself occupies the transmit/receive queues, not the GPU.
        base_fee=sum(self.g.t_pre(min(1024,end-a),a) for a in range(start,end,1024))
        cost=max(base_fee,fees)*(1+self.W['beta_pre'])
        return path,cost,eta,wire
    def price(self,s,p):
        if self.offer is not None and self.offer[0]==s.id:
            assert p==s.ctx
            return self.offer[1]
        return super().price(s,p)
    def enqueue(self,h,j):
        if self.offer is not None and j.kind=='sb' and self.offer[0]==j.sid:
            s=self.S[j.sid]
            assert j.p0+j.n<=s.kv and h.id==s.sb and self.op.get(s.id) is j
            j.dest=Pipe(s.host,h.id,self.offer[2])
        return super().enqueue(h,j)
    def optimise(self):
        super().optimise()
        if self.route_mode=='base' or self.admit_q or not self.active:return
        t=perf_counter_ns()
        mem,work,credit=self.inputs()
        if mem<=0 or work<=0:return
        # Same shortest-context priority, one extra plan per endpoint per tick.
        options=sorted((s for s in self.active.values() if self.available(s) and s.kv>=s.ctx and
                        s.ctx>=256 and self.g.t_replay(s.ctx)>=.60*self.W['slo']),key=lambda s:(s.ctx,s.id))
        reserved=set()
        for s in options:
            fresh=s.sb is None
            amount=s.ctx-s.sb_len+512*int(fresh)
            if amount>mem or (fresh and not credit) or s.host in reserved:continue
            if s.state=='think' and s.ctx>=9000:continue
            # Respect the context limit using only positions already observed.
            m=sum(max(0,v-max(u,s.sb_len)) for u,v in self.spans.get(s.id,()))
            if m*self.rate<=self.threshold:continue
            plan=self.repair_route(s)
            assert plan is not None
            path,fee,eta,wire=plan
            if fee>work:continue
            hosts=self.live.values() if fresh else [self.H[s.sb]]
            good=(h for h in hosts if h.present and not h.leaving and h.id!=s.host and h.id not in reserved
                 and self.free(h,True)>=self.bud(s,s.ctx+512) and self.free(h,False)>=amount
                 and (self.site!='synthetic' or self.H[s.host].gar!=h.gar))
            h=min(good,key=lambda h:(h.ngen,len(h.prim),len(h.sb),self.queue(h),self.risk(h,[30.]),h.id),default=None)
            if h is None:continue
            self.offer=(s.id,fee,path)
            try:
                ok=self.commit(s,h,s.ctx)
            finally:
                self.offer=None
            assert ok
            if self.scoring():
                self.c['repair_issued']+=1
                self.c['repair_planned_kv']+=wire
                self.c['repair_credit_s']+=fee
            reserved.update([h.id,s.host])
            mem-=amount;work-=fee;credit-=int(fresh)
        if self.scoring():self.repair_times.append((perf_counter_ns()-t)*1.e-6)
    def matches(self,j):
        s=self.S[j.sid];r=j.dest;h=self.H[r.receiver]
        return s.sb==h.id and self.op.get(s.id) is j and not h.gone and not h.leaving and s.sb_busy
    def on_retry_hist(self,hid,j):
        if not self.matches(j):return
        h=self.H[hid]
        assert j not in h.q
        h.q.append(j)
        self.kick(h)
    def on_pack_hist(self,hid,marker):
        h=self.H[hid]
        if not h.gone and h.run is marker:
            h.run=None
            self.kick(h)
    def on_receive_hist(self,hid,arg):
        j,k=arg
        r=j.dest
        assert r.in_flight
        r.in_flight=False
        if not self.matches(j):return
        # An interrupted source before packet confirmation earns no new prefix.
        if self.H[r.source].gone or self.H[r.source].leaving or self.S[j.sid].host!=r.source:return
        assert not r.arrived
        r.arrived=k
        self.on_retry_hist(hid,j)
    def on_hidden_hist(self,hid,arg):
        j,k=arg
        h=self.H[hid]
        if h.gone or h.run is not j:return
        h.run=None
        if self.matches(j):
            j.dest.at+=k
            h.q.append(j)
        self.kick(h)
    def block(self,h,j,dt):
        assert h.run is None
        h.run=j;h.busy_until=self.now+dt
        charged=max(0.,min(self.now+dt,h.dep,self.W['m1'])-max(self.now,self.W['m0']))
        self.gpu_sb+=charged
        self.measured_repair+=charged
    def kick(self,h):
        if h.run is not None or h.gone or not h.q:return super().kick(h)
        # All foreground and recovery work takes precedence, including late jobs.
        if any(j.kind!='sb' for j in h.q):return super().kick(h)
        j=min(h.q,key=lambda j:(j.dl,j.seq))
        if not isinstance(j.dest,Pipe):return super().kick(h)
        r=j.dest
        if not self.matches(j):
            h.q.remove(j)
            return self.kick(h)
        if h.ngen>self.W['sb_max_gen']:return super().kick(h)
        pos=j.p0+j.done
        if pos not in r.segments:return super().kick(h)
        assert not r.in_flight
        n,gen=r.segments[pos]
        assert n>0 and r.at<n
        h.q.remove(j)
        source=self.H[r.source]
        if source.gone or source.leaving or self.S[j.sid].host!=source.id:
            return self.kick(h)
        if r.arrived:
            k=r.arrived
            r.arrived=0
            assert 0<k<=n-r.at
            dt=profile()[k]*(1+self.W['beta_pre']*int(h.ngen>0))
            self.block(h,j,dt)
            if gen:
                # Publish only the acknowledged start of the historical span.
                if n>k:r.segments[pos+k]=(n-k,True)
                self.push(self.now+dt,'chunk',h.id,(j,k))
            elif r.at+k==n:
                # Atomic publication of the original input block.
                r.at=0
                self.push(self.now+dt,'chunk',h.id,(j,n))
            else:self.push(self.now+dt,'hidden_hist',h.id,(j,k))
            return
        # Source service is preemptible between packets. Never preempt a running job.
        if source.run is not None:
            self.push(max(source.busy_until,self.now)+1.e-8,'retry_hist',h.id,j)
            return self.kick(h)
        k=packet_table(self.speed)[n-r.at][2]
        assert self.hops==2 and k in (1,2,4)
        dt=profile()[k]*(1+self.W['beta_pre']*int(source.ngen>0))
        marker=SimpleNamespace(kind='sb',sid=j.sid)
        self.block(source,marker,dt)
        self.push(self.now+dt,'pack_hist',source.id,marker)
        wire=k*UNIT*8/(self.speed*1.e6)
        tx=max(self.now+dt,self.tx.get(source.id,0.))+wire
        rx=max(tx,self.rx.get(h.id,0.))+wire
        self.tx[source.id]=tx;self.rx[h.id]=rx
        r.in_flight=True
        self.push(rx,'receive_hist',h.id,(j,k))
        if self.scoring():
            self.extra_bytes+=2*k*UNIT
            self.c['repair_sent']+=k
            self.c['repair_packets']+=1
        return self.kick(h)
    def on_chunk(self,hid,arg):
        j,k=arg
        if j.kind=='sb' and isinstance(j.dest,Pipe) and self.matches(j) and self.H[hid].run is j:
            if self.scoring():
                if j.p0+j.done in j.dest.segments:self.c['repair_received']+=k
                if j.done+k==j.n:self.c['repair_finished']+=1
        return super().on_chunk(hid,arg)
    def summary(self,*a):
        v=super().summary(*a)
        assert self.offer is None and self.extra_bytes==self.c['repair_sent']*2*UNIT
        v['repair_network_gb']=self.extra_bytes/1.e9
        v['live_network_gb']=v['network_gb']
        v['charged_network_gb']=v['network_gb']+v['repair_network_gb']
        v['repair_dma_s']=self.measured_repair
        v['repair_tick_ms']=float(np.percentile(self.repair_times,99)) if self.repair_times else 0.
        for k in ('repair_issued','repair_finished','repair_sent','repair_packets','repair_received','repair_credit_s','repair_planned_kv'):
            v[k]=self.c[k]
        return v

def simulate_repair(j,pack,a,measured=True,cut=None,perturb=False):
    class Model(Repair):
        route_mode=a
        append_fee=append_cost()
    v=runone(j,pack,'base.full',Model,cut,perturb)
    if cut is None:v.update(arm=a)
    return v
protect_run.prepare=clean_inputs
protect_run.simulate=simulate_repair
ARMS=['base','compute','copy','split']
NEW='resident_route_checked'
NOTE="""Development, no holdout. Same 24 schedules, model, arrivals, 1s, 20% reserve, 12% work and 100 Mbps each way. Bound early full with continuity+stale skip unchanged. After its usual schedule use only remaining admissions, memory and work. For otherwise blocked stale histories compare baseline, full sequential target rebuild, transmitting all eligible KV, or sending historical generated positions and rebuilding input on receiver. Always recompute final historical position locally per turn. Stop-and-wait packet lengths 1/2/4 based on isolated duration, two hops shared with live traffic. Conservative bill of a loopback time at EACH endpoint plus original target compute. Count both history and live bytes. No behavior changes after reviewing results. Compare D,A,exposures, on-time, tail, resources and all partial and failed attempts. This is a developmental simulation only."""
if __name__=='__main__':
    study(NEW,sample(),ARMS,NOTE,FF+['continuity_confirm.py','resident_route.py','recovery_certificate.py'])
