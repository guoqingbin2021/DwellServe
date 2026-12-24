"""Synthetic replication of one frozen controller. Only fresh seeds; no changes to the controller."""
from policy_run import *
import admission,protect_run
from check_recovery import greedy
from unittest.mock import patch
from functools import partial
def scarce(n,hosts,edges,augment=False):
    # Same graph. Start with the least flexible request and prefer its warm, then fastest edge.
    adj=[[]for _ in range(n)]
    for (i,h),(warm,cost) in edges.items():adj[i].append((not warm,cost,h))
    adj=[[x[2] for x in sorted(opts)]for opts in adj]
    order=sorted((i for i in range(n)if adj[i]),key=lambda i:(len(adj[i]),i))
    owner={}
    def place(i,seen):
        for h in adj[i]:
            if h not in seen and h not in owner:
                owner[h]=i
                return True
        if augment:
            for h in adj[i]:
                if h in seen:continue
                seen.add(h)
                if place(owner[h],seen):
                    owner[h]=i
                    return True
        return False
    for i in order:place(i,set())
    result={i:h for h,i in owner.items()}
    assert len(result)==len(owner) and all((i,h) in edges for i,h in result.items())
    return result
SOLVE={'matched_bound':admission.assignment,'edge_greedy':greedy,'scarce':scarce,'augment':partial(scarce,augment=True)}
def apply(j,pack,a,measured=True,truncate=None,perturb=False):
    assert measured
    if a=='bound':return evaluate(j,pack,'bound',0.,truncate,perturb)
    with patch.object(admission,'assignment',SOLVE[a]):
        result=evaluate(j,pack,'matched_bound',0.,truncate,perturb)
    if truncate is None:result['arm']=a
    return result
protect_run.simulate=apply
def jobs():
    return [dict(phase='validation',day=str(seed),seed=seed,site='synthetic',slots=16,group_size=size,shift=shift,
            domain='shift'if shift else 'regular',profile='8B',work_frac=.12)
        for shift in (False,True)for size in (1,2,4)for k in range(80 if size==4 else 32)
        for seed in [3100000+int(shift)*1000+size*100+k]]
if __name__=='__main__':
    protect_run.run('recovery_holdout',jobs(),list(SOLVE)+['bound'],'calibrated',
      """Synthetic replication of the exact first-slot solver. 16 hosts, 3 cuts each, no warnings, 15s return, size 1/2/4, regular/shifted. Fixed policy and task bank. New seeds only. Primary family on four-host shocks: matched_bound vs edge_greedy, scarce and augment, D and A per 10k schedules equally weighted. Centered max absolute standardized displacement, six simultaneous 95% bands, 30000 paired bootstrap draws stratified by shift. Claim a distinct benefit of weights only if superior on both vs all three. Secondary bound, 1/2 shocks, split by shift, aggregate calls and event rates. No tuning, no cloud.""",
      ['recovery_holdout.py','check_recovery.py','runs/recovery_control/plan.json'])

