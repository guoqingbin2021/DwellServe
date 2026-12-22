"""A prepaid cap on withholding the last primary-sized slot; one opportunity per FIFO head."""
from ds_cover_controller import build
from collections import Counter
import math
MAX=30
RATE=.01
def admit_plan(available,expired,alone,already,credit):
    # Maximise the length of a single feasible lease. No claim for long-run scheduling.
    if available!=1 or not expired or alone or already or credit<1.:return 0.
    return min(MAX,credit)
def wrap(parent,policy):
    bounded=policy in ('bounded','bounded_idle')
    if policy=='fixed':parent=build(parent,True,True)
    if bounded:parent=build(parent,False,policy=='bounded')
    class Ledger(parent):
        def attach_group(self):
            super().attach_group()
            self.dslease_ledger=[];self.dslease_owner=None;self.dslease_reserved_once=set();self.dslease_serialno=0
            self.dslease_lastclock=None;self.dslease_total_service=0.;self.dslease_writes=0.;self.dslease_trace_room=0.
            self.dslease_delayed_s=0.;self.dslease_armed=None;self.dslease_extra_audit=Counter()
            self.dslease_count_loss_all=0
        def session_lost(self,s,h):
            self.dslease_count_loss_all+=1
            return super().session_lost(s,h)
        def account(self,t):
            if bounded:
                if self.dslease_lastclock is not None:
                    dt=max(0.,t-max(self.dslease_lastclock,self.W['t_start']))
                    self.dslease_total_service+=dt*len(self.live)*2
                    self.dslease_trace_room=min(float(MAX),self.dslease_trace_room+dt*len(self.live)*2*RATE)
                self.dslease_lastclock=t
            return super().account(t)
        def cancel_wait(self):
            if self.dslease_owner is None:return
            self.dslease_delayed_s+=self.now-self.dslease_armed
            self.dslease_owner=None
        def on_prepaid_end(self,sid,num):
            if self.dslease_owner==sid and num==self.dslease_serialno:
                self.cancel_wait()
                if self.admit_q:self.drain_admit()
        def try_admit(self,s):
            if not bounded:return super().try_admit(s)
            count=0
            for h in self.live.values():
                if h.present and not h.leaving:count+=self.free(h,True)//12512
                if count>1:break
            if self.dslease_owner is not None:
                assert self.dslease_owner==s.id
                if count==1 and len(self.live)>1 and self.active:return False
                if count!=0:self.cancel_wait()
            if self.dslease_owner is None:
                charged=admit_plan(count,self.now-s.t0>self.W['slo'],len(self.live)<2 or not self.active,
                                   s.id in self.dslease_reserved_once,self.dslease_trace_room)
                if charged:
                    assert self.now>s.t0+self.W['slo'] and count==1 and s.id not in self.dslease_reserved_once
                    self.dslease_owner=s.id;self.dslease_armed=self.now
                    self.dslease_serialno+=1
                    self.dslease_reserved_once.add(s.id)
                    self.dslease_ledger.append([self.now,self.dslease_total_service,self.dslease_trace_room,charged])
                    self.dslease_trace_room-=charged;self.dslease_writes+=charged
                    assert self.dslease_writes<=RATE*self.dslease_total_service+1e-6
                    self.push(self.now+charged,'prepaid_end',s.id,self.dslease_serialno)
                    return False
            return super().try_admit(s)
        def summary(self,*args):
            z=super().summary(*args)
            assert not self.admit_q and self.dslease_owner is None
            assert self.dslease_delayed_s<=self.dslease_writes+1e-6 and self.dslease_writes<=RATE*self.dslease_total_service+1e-6
            late=set();affected=set()
            for at,c,p,hit,stall,i in self.calls:
                if p+stall>self.W['slo']:
                    late.add(i)
                    if hit:affected.add(i)
            assert len(late)>=z['A'] and len(affected)>=z['D']
            z.setdefault('policy',{}).update(charged=self.dslease_writes,held_time=self.dslease_delayed_s,capacity_s=self.dslease_total_service,
                leases=len(self.dslease_ledger),all_D=len(affected),all_A=len(late),all_losses=self.dslease_count_loss_all,
                sum_wait=sum(self.wait.values()),last_wait=max(self.wait.values()),debits=self.dslease_ledger)
            return z
    return Ledger

