"""Single developmental ablation. Protect the remaining per-stream packing debit at optional admission."""
from resident_route import *
from math import floor
NAME_R='resident_reserve'
DESCR="""One budget-ablation arm for prior resident_route_checked, reuse exactly the original 24 sample() jobs. Before admitting a split extension, retain enough 30s compute credits for the maximum remaining packet sends of current streams and a new stream it would create. Causal, no change to stale threshold, workloads, protection, credit, links or foreground. No cap or threshold search. Check predicted cap drops and D, A, exit rate, memory, GPU and total network against both the archived split arm and the original no-extension arm. A local reservation at an instant does not promise budget to future new work or survival of nodes."""
# block arrivals limited by log capacity, position generation and ACK serialization
def count_bound(t,end,start,step,confirmed,busy,k,interval):
    assigned=confirmed+k*int(busy)
    assert step>0 and 0<=assigned<=512 and k in (1,2,4) and interval>0
    cap=(512-assigned)//k
    ready=max(0,floor(((end-start+1.e-7)/step-1-assigned)/k))
    acks=max(0,1+floor((end-t+1.e-7)/interval))
    return min(cap,ready,acks)
def exhaustive():
    import itertools
    count=0
    for k,step,L,gap,t,window,busy in itertools.product((1,2,4),(.02,.04,.08,.16),(0,8,32,500,508),(.025,.05,.10),(.1,1.1,20.1,47.1),(.02,.1,1.,15.,30.),(False,True)):
        if L+busy*k>512:continue
        paid=L+busy*k
        at=t
        taken=0
        while paid+k<=512:
            at=max(at,(paid+k+1)*step+1.e-8)
            if at>=t+window:break
            taken+=1;paid+=k;at+=gap
        bound=count_bound(t,t+window,0.,step,L,busy,k,gap)
        assert taken<=bound
        count+=1
    print('reservation upper bound checked against',count,'small packet schedules')
class Reserve(Repair):
    route_mode='split'
    def potential(self,t0,step,covered,busy,k,end):
        hop=self.hops*k*UNIT*8/(self.speed*1.e6)
        return count_bound(self.now,end,t0,step,covered,busy,k,hop+profile()[k])
    def obligations(self,s,b):
        end=self.W['t_start']+30*(b+1)
        reserve=0.
        for sid,log in self.books.items():
            if log.owner not in self.live or log.target not in self.live:continue
            k=self.segments[sid]
            n=self.potential(log.stamp[-1],log.step,log.length,log.busy,k,end)
            reserve+=n*profile()[k]
        if s.id not in self.books and s.state=='gen' and self.segments.get(s.id) and s.id in self.steps:
            k=self.segments[s.id]
            reserve+=self.potential(s.gen_start,self.steps[s.id],0,False,k,end)*profile()[k]
        return reserve
    def repair_route(self,s):
        plan=super().repair_route(s)
        if plan is None:return None
        path,cost,eta,wire=plan
        b=int((self.now-self.W['t_start'])//30)
        residual=30*self.W['work_frac']*len(self.live)-self.budget_use.get(b,0.)
        if cost>residual:return plan
        fee=self.obligations(s,b)
        if cost+fee>residual:
            if self.scoring():self.c['reserve_refused']+=1
            return path,float('inf'),eta,wire
        return plan
    def commit(self,s,h,p):
        extra=self.offer is not None
        ok=super().commit(s,h,p)
        if ok and extra:
            b=int((self.now-self.W['t_start'])//30)
            residual=30*self.W['work_frac']*len(self.live)-self.budget_use.get(b,0.)
            assert residual+1.e-6>=self.obligations(s,b)
            self.c['credit_checked']+=int(self.scoring())
        return ok
    def summary(self,*a):
        v=super().summary(*a)
        v.update(reserve_refused=self.c['reserve_refused'],credit_checked=self.c['credit_checked'])
        assert v['repair_issued']==v['credit_checked']
        return v
def reserve(j,pack,a,measured=True,cut=None,perturb=False):
    assert a=='reserve'
    class Model(Reserve):
        append_fee=append_cost()
    v=runone(j,pack,'base.full',Model,cut,perturb)
    if cut is None:v.update(arm=a)
    return v
protect_run.prepare=clean_inputs
protect_run.simulate=reserve
if __name__=='__main__':
    exhaustive()
    study(NAME_R,sample(),['reserve'],DESCR,FF+['continuity_confirm.py','resident_route.py','recovery_certificate.py','resident_reserve.py','runs/resident_route_checked/plan.json'])
