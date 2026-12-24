"""Timing sensitivity, not a new holdout. Keep the previously frozen request stream unchanged."""
from recovery_holdout import apply,jobs
from policy_run import *
import protect_run
raw=prepare
def stagger(j):
    assert j['group_size']==4
    E,R,g,hosts,dw,dur,w,tasks,signature=raw(j)
    # Synthetic generator emits four consecutive lifetimes per physical slot.
    assert len(hosts)==64 and all(hosts[k][1]==0 for k in range(0,64,4))
    alt=[]
    for k,(domain,t,e,a,u) in enumerate(hosts):
        assert domain==k//16
        offset=(k//4%4)*.001
        start=0. if t==0 else t+offset
        end=e+offset if e<1200 else e
        assert int(start//60)==a
        if k%4:assert abs(start-alt[-1][2]-15.)<1.e-8
        alt.append((domain,start,end,a,u))
    for k in range(0,64,16):
        for r in range(3):
            times=[alt[k+r+4*i][2]for i in range(4)]
            assert all(abs(v-times[0]-i*.001)<1.e-8 for i,v in enumerate(times))
    assert signature==fingerprint([hosts,tasks])
    return E,R,g,alt,dw,dur,w,tasks,fingerprint([alt,tasks])
protect_run.prepare=stagger
protect_run.simulate=apply
ARMS=['matched_bound','edge_greedy','augment','bound']
if __name__=='__main__':
    protect_run.run('recovery_skew',[j for j in jobs()if j['group_size']==4],ARMS,'calibrated',
      """Timing sensitivity on all replication 4-host schedules, unchanged tasks, within-domain physical departure offsets 0/1/2/3ms and matching subsequent arrival offsets. Preserve exact ties across domains if they already occur. No detection latency, no coalescing window. Pair original and staggered D and A per 10k. Descriptive only.""",
      ['recovery_skew.py','recovery_holdout.py','check_recovery.py','runs/recovery_holdout/plan.json'])

