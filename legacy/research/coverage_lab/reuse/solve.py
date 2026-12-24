"""The existing Retire pass with a work-conserving upper bound on one deferred admission.
Keep is used as the parent so the same retirement pass is executed exactly once.
"""
from experiment import *
from liveflow import flow
from ds_cover_controller import build
from ds_retire_gate import protect,retire,SLOT,UNIT,SCALE
from common import gap,touch
def create(policy,name,decisions=None):
    assert name in ('reuse','silent','zero','always')
    bridge=name in ('reuse','always')
    parent=flow(wrap(build(policy('keep'),False,bridge),'retire'))
    class Return(parent):
        def attach_group(self):
            super().attach_group()
            self.earned=0;self.spent=0;self.prev_fund=0
            self.next_offer=-1.;self.waiters=set()
            self.flow_samples=[]
            self.replayed=0
            assert self.W['agent_ctx_cap']+512==SLOT and self.W['tick']==1
            assert self.speed==100 and self.W['work_frac']==.12 and self.P['limit']==.20
        def decide(self,inputs,y):
            if decisions is not None:
                value=decisions[self.replayed]
                assert y==value,(self.replayed,y,value)
                y=value
            self.replayed+=1
            self.policy_trace.append([*inputs,y])
            return bool(y)
        def optimise(self):
            for a in self.active.values():
                if a.sb is None or a.sb_busy or not touch(self,a):continue
                n=gap(self,a)
                if not n:continue
                flag=retire(n,self.rate,self.threshold,True,False)
                if self.decide([0,n,self.rate,self.threshold],flag):
                    if self.scoring():
                        self.effort.update(released=1,released_slots=self.H[a.sb].sb[a.id])
                    self.relinquish=a.id
                    try:self.drop_sb(a)
                    finally:self.relinquish=None
            return super().optimise()
        def account(self,t):
            if name not in ('zero','always') and self.dsreuse_when and t>self.now:
                dt=int((t-self.now)*SCALE)
                if dt:
                    idle=0
                    for i in set(self.dsreuse_when.values()):
                        h=self.H[i]
                        self.clear_empty(h)
                        if self.dsreuse_unused[i]:
                            n=sum(q[1]for q in self.dsreuse_unused[i])
                            assert n<=self.free(h,False),(h.id,n,self.free(h,False))
                            idle+=n
                    space=max(0,int(self.P['limit']*len(self.live)*self.g.cap-self.mass))
                    if idle>0 and space>0:
                        self.earned+=min(idle,space)*dt
                        self.rv['time_checks']+=1
                        if space<idle:self.rv['capped']+=1
            return super().account(t)
        def on_return_tick(self,t,b):
            if t==self.next_offer:
                self.next_offer=-1.
                if self.admit_q:self.drain_admit()
        def try_admit(self,s):
            if name=='zero' or self.now-s.t0<=self.W['slo'] or not self.active or len(self.live)<2:
                return super().try_admit(s)
            slots=0
            for h in self.live.values():
                if h.present and not h.leaving:slots+=self.free(h,True)//SLOT
                if slots>=2:break
            if slots!=1:return super().try_admit(s)
            if self.now<self.next_offer:return False
            urgent=int(any(k=='rec'for k,_ in self.admit_q))
            if name=='always':return super().try_admit(s)if urgent else False
            addition=self.earned-self.prev_fund;self.prev_fund=self.earned
            inputs=[1,addition,slots,1,1,urgent]
            flag=protect(self.earned-self.spent,self.W['tick'],slots,1,1,urgent)
            if not self.decide(inputs,flag):return super().try_admit(s)
            self.spent+=UNIT
            assert self.spent<=self.earned
            self.waiters.add(s.id);self.rv['holds']+=1
            self.next_offer=self.now+self.W['tick']
            self.push(self.next_offer,'return_tick',self.next_offer,None)
            return False
        def summary(self,*args):
            assert self.spent<=self.earned and self.replayed==len(self.policy_trace)
            if decisions is not None:assert self.replayed==len(decisions)
            self.rv.update(deferred=len(self.waiters),earned_area=self.earned/SCALE,spent_area=self.spent/SCALE)
            return super().summary(*args)
    return Return
def runitem(cell):
    j,phase,arms=cell
    todo=[a for a in arms if not (HERE/(phase+'_'+a)/(str(j['seed'])+'.gz')).is_file()]
    if not todo:return
    b,p,ref=setup(j,phase)
    for arm in todo:
        x,z=simulation(j,b,p,ref,phase,arm,lambda policy:create(policy,arm))
        if arm in ('zero','always'):
            other=ref['retire'if arm=='zero'else'fixed']
            assert x['losses']==other['losses'] and x['events']==other['events']
            assert all(x['row'][k]==other['row'][k]for k in ('D','A','within','gpu','charged_network_gb','released'))
        emit(HERE/(phase+'_'+arm)/(str(j['seed'])+'.gz'),x)
if __name__=='__main__':
    phase,arms=sys.argv[1],sys.argv[2].split(',')
    js=roster(phase)
    for a in arms:(HERE/(phase+'_'+a)).mkdir(exist_ok=True)
    if sys.argv[3]=='check':
        for j in (js[-1],js[0]):runitem((j,phase,arms));print(j['seed'],flush=True)
    else:
        write(HERE/(phase+'-reuse-plan.json'),dict(phase=phase,jobs=[j['seed']for j in js],arms=arms,code={n:t.sha(HERE/n)for n in ['experiment.py','solve.py','ds_retire_gate.py','liveflow.py','counterfactual.py']},
          scope='All previously used schedules. Reuse, same credit without queued offers (silent), ordinary Retire (zero), continuous old guard (always). Match original on all loss records, resource and outcome totals for zero/always. All policy arms run through drain without observing the evaluation window. Same 8B throughput model, 100Mbps, 12% and 20% caps, SLO 1s. No new seed. One simultaneous family per cohort: Reuse minus zero, silent, always, Load and Keep for T, D, A and fraction with a standby and room; 30000 resampled dates and fixed calendar weeks. Treat cost as cost. Report every schedule. Check local pivotal commitments by withdrawing last dependent allocation for each reached loss including failures. No independent test or deployment claim.'))
        pool(runitem,[(j,phase,arms)for j in js],int(sys.argv[3]))
        for a in arms:simple(phase,a)

