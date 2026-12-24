"""Choose the collection interval from completed clusters of observed departures only."""
from window_recovery import *
from recovery_skew import stagger,raw
from math import ceil
from collections import deque
CAP_MS=10
def choose(spans):
    # Minimize booked wait + a 10ms penalty for missing the last observed exit.
    # Span is rounded up to the next millisecond. No nonzero wait without evidence.
    if not spans:return 0
    return min({0,*spans},key=lambda d:(len(spans)*d+CAP_MS*sum(t>d for t in spans),d))
class Adaptive(Window):
    def attach_group(self):
        super().attach_group()
        self.origin=None;self.latest=None;self.past=deque(maxlen=32)
        self.delay=0.
        mark=self.on_freeze
        def freeze(ids,arg):
            mark(ids,arg)
            self.observe_time()
            if self.delay==0. and sum(len(self.H[i].prim)for i in ids)>1:
                assert not self.waiting and not self.pending
                self.waiting=set(ids)
        self.on_freeze=freeze
    def observe_time(self):
        now=self.now
        if self.latest==now:return
        if self.origin is None:self.origin=now
        elif now-self.origin>CAP_MS*.001+1.e-9:
            self.past.append(min(CAP_MS,ceil((self.latest-self.origin)*1000-1.e-6)))
            self.origin=now
            if self.deadline is None:self.delay=choose(self.past)*.001
        self.latest=now
    def on_hdep(self,hid,arg):
        self.observe_time()
        if self.delay==0.:return Recovery.on_hdep(self,hid,arg)
        return super().on_hdep(hid,arg)
    def session_lost(self,s,h):
        if self.delay==0.:return Recovery.session_lost(self,s,h)
        return super().session_lost(s,h)
    def summary(self,*args):
        for ex in self.exits.values():
            for q in ex['loss']:
                if 'hold'not in q:
                    assert q['t']==ex['t']
                    q.update(hold=0.,fault_t=ex['t'],at_loss=q['state'])
        return super().summary(*args)
def simulate(j,pack,a,measured=True,truncate=None,perturb=False):
    if not a.startswith('adaptive_'):return apply(j,pack,a,measured,truncate,perturb)
    route=a.removeprefix('adaptive_')
    with patch.object(policy_run,'Recovery',Adaptive),patch.object(admission,'assignment',SOLVE[route]):
        r=evaluate(j,pack,'matched_bound',0.,truncate,perturb)
    if truncate is None:r['arm']=a
    return r
def build(j):
    if j['seed']<3200000:return inputs(j)
    E,R,g,hosts,dw,dur,w,tasks,signature=raw(j)
    # In each simulated domain one node leaves at nominal time; three independently
    # lag by up to 8ms. Randomize their order every time. Preserve the 15s return.
    assert len(hosts)==64 and j['group_size']==4
    rng=random.Random(1452208+j['seed'])
    lag={}
    for b in range(4):
        for r in range(3):
            offsets=[0.]+[rng.uniform(0.,.008)for _ in range(3)]
            rng.shuffle(offsets)
            for i,v in enumerate(offsets):lag[b*16+4*i+r]=v
    alt=[]
    for k,(b,t,e,a,u) in enumerate(hosts):
        start=t+lag[k-1] if k%4 else t
        end=e+lag.get(k,0.)
        if k%4:assert abs(start-alt[-1][2]-15.)<1.e-8
        assert int(start//60)==a and b==k//16
        alt.append((b,start,end,a,u))
    assert signature==fingerprint([hosts,tasks])
    return E,R,g,alt,dw,dur,w,tasks,fingerprint([alt,tasks])
def fresh():
    return [dict(phase='validation',day=str(seed),seed=seed,site='synthetic',slots=16,group_size=4,shift=shift,
            domain='shift'if shift else 'regular',profile='8B',work_frac=.12)
        for shift in (False,True)for k in range(80)for seed in [3200400+1000*int(shift)+k]]
protect_run.prepare=build
protect_run.simulate=simulate
def run():
    files=['adaptive_window.py','window_recovery.py','recovery_holdout.py','recovery_skew.py','check_recovery.py','runs/window_check/plan.json']
    protect_run.run('adaptive_check',case_list(),['adaptive_matched_bound'],'calibrated',
      """Development safety check. Join to already scored inputs by input digest. Require exact decision and endpoint identity if no positive wait. No tuning.""",files)
    protect_run.run('adaptive_fresh',fresh(),['adaptive_matched_bound','matched_bound','wait_matched_bound','adaptive_edge_greedy','adaptive_augment'],'calibrated',
      """Separate synthetic stress only; same task bank. Fresh 80 regular and 80 shift groups of four sharing a cut with independent 0-8ms lags following the first exit. Fixed 10ms cap and penalty, last 32 completed spans in 1ms units. Primary adaptive exact vs instant exact, fixed 5ms exact, equally adaptive edge greedy and augment. D and A per 10k equally weighted across seeds. 30000 resamples within regime and eight simultaneous 95% bands. Require superiority on both to claim an advantage over a baseline. No tuning. No new cloud.""",files)
if __name__=='__main__':run()

