"""Local replay shared by placement and protection comparisons. No external service calls."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from notification_replay import Timed,lag_draws,costs,build
import policy_run,admission,protect_run,trials
from policy_run import *
from profile_cost import mixed
from unittest.mock import patch
from bisect import bisect_right as right
from collections import defaultdict
from math import ceil
from itertools import chain
from factor import Controlled,AgentCapacity
from market import Bid
import argparse
@lru_cache(18)
def past(site,day):
    byuser=defaultdict(list);slot=defaultdict(list);alltimes=[]
    for dt,a,b,u in d.records(site):
        if dt>=day or dt>=str(datetime.date.fromisoformat(day)-datetime.timedelta(days=1)):continue
        if b>2880:continue
        if u:byuser[u].append((a,b*60))
        slot[a//60].append(b*60);alltimes.append(b*60)
    return byuser,{k:sorted(x)for k,x in slot.items()},sorted(alltimes)
def histories(j,hosts):
    if j['site']=='synthetic':return {}
    users,cohort,pool=past(j['site'],j['day'])
    return {i:(sorted(t for a,t in users.get(u,())if abs(a-minute)<=120),cohort.get(minute//60,()),pool)
            for i,(_,_,_,minute,u)in enumerate(hosts)}
def prob(rows,t,horizons):
    # posterior mean of departure probability at each horizon under two levels of shrinkage
    prev=.5
    for x,c in zip(reversed(rows),(1.,20.,6.)):
        k=right(x,t);n=len(x)-k
        hits=sum(right(x,t+h)-k for h in horizons)/len(horizons)
        prev=(hits+c*prev)/(n+c)
    return prev
class Placement:
    def estimate(self,h,life):
        if not self.history:return self.match(h,life,0.)
        key=h.id,int(self.now//10),tuple(life)
        if key not in self.estimates:
            self.estimates[key]=prob(self.history[h.id],10*key[1],life)
        return self.estimates[key]
    def initial(self,s,need,exclude):
        if self.placement=='base':return super().initial(s,need,exclude)
        assert need==self.W['agent_ctx_cap']+512
        self.places+=1
        x=s.calls[0][0];deadline=self.W['slo']-(self.now-s.t0)
        life=self.resid_life_samples(s)
        opts=[]
        for h in self.live.values():
            if h.id in exclude or not h.present or h.leaving or s.id in h.sb or self.free(h,True)<need:continue
            back=self.queue(h)
            service=mixed(x) if h.ngen else self.g.t_replay(x)
            miss=back+service>deadline
            risk=self.estimate(h,life)
            rank=(miss,len(h.prim),risk,back+service,h.id)
            opts.append((rank,h))
        if not opts:return None
        return min(opts,key=lambda z:z[0])[1]
    def attach_group(self):
        self.estimates={}
        super().attach_group()
    def hosts(self,s,p):
        for h in super().hosts(s,p):
            if self.isolated and (h.ngen or h.run or h.q or h.prim):continue
            yield h
class Short(Controlled):
    style='need'
def runone(j,pack,arm,cls=Placement,truncate=None,perturb=False):
    scenario=j.get('scenario','independent')
    lag=lag_draws(j,scenario,pack[3],costs())
    name,route=arm.split('.')
    baseline=route in ['risk_need','load_need','risk_full','load_full','timer','frugal']
    ref='matched_bound' if not baseline else route
    alt=route in ['short','full']
    pre=histories(j,pack[3]) if name!='base' else {}
    class Model(cls,Timed):
        history=pre
        scheme='instant'
        lags=lag
        rate=costs()['sequential8']/8
        isolated='idle' in name
        placement=name
        engine_arm=route
    factory0=trials.factory
    def factory(E,a,job,w):
        if alt:
            class Parent(Controlled,trials.Opportunity,AgentCapacity,E.Sim):
                style='need'if route=='short'else 'full'
            pol=E.P(a,'least','eager','eager','edf','none',True)
            pol.update(trim=True,on_tick=lambda sim:sim.optimise())
            return Parent,pol,'joint'
        Parent,pol,first=factory0(E,a,job,w)
        if route=='density':Parent.variant='greedy_switch_cut_band'
        return Parent,pol,first
    with patch.object(policy_run,'Recovery',Model),patch.object(trials,'factory',factory):
        r=policy_run.evaluate(j,pack,ref,0.,truncate,perturb)
    if truncate is not None:return r
    r['arm']=arm
    return r
def inputs(j):
    return build(j) if j['domain']!='trace' and j['group_size']==4 and j['seed']>=3200000 else prepare(j)
def dev():
    return [x for x in schedules('train') if x['domain']=='trace']+[
        dict(phase='train',day=str(seed),seed=seed,site='synthetic',slots=16,group_size=4,shift=shift,
             domain='shift'if shift else 'regular',profile='8B',work_frac=.12)
        for shift in (False,True)for k in range(12)for seed in [3850400+1000*int(shift)+k]]
FILES2=['field.py','notification_replay.py','adaptive_window.py','window_recovery.py','recovery_holdout.py','recovery_skew.py','check_recovery.py','results/failover-costs.json']
def launch(name,jobs,arms,klass,description,extra=()):
    def invoke(j,pack,a,measured=True):return runone(j,pack,a,klass)
    # ProcessPool workers use the top-level module entry points defined at import.
    if __name__=='__main__':protect_run.simulate=invoke
    protect_run.run(name,jobs,arms,'calibrated',description,FILES2+list(extra))
protect_run.prepare=inputs
protect_run.simulate=runone
def invoke(j,pack,a,measured=True):return runone(j,pack,a,Placement)
protect_run.simulate=invoke
if __name__=='__main__':
    launch('field_dev',dev(),['base.bound','base.short','base.density','base.risk_need','base.load_need','bayes.bound','idle.bound','bayes.short'],Placement,
    'Development only. 24 station days plus 24 synthetic. All process lag, no waiting or new network allowance, first 8 interrupted token replay rates. No validation selection.')


